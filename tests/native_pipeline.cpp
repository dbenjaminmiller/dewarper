#include "dewarper/pipeline.hpp"
#include "dewarper/export_policy.hpp"
#include "dewarper/project_batch.hpp"
#include "../src/pipeline_internal.hpp"
#include "../src/render_cache.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <tiffio.h>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace fs = std::filesystem;
using namespace dewarper;
using json = nlohmann::json;
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
fs::path testWorkRoot(const char *program) {
    if (const char *configured = std::getenv("DEWARPER_TEST_WORK"); configured && *configured)
        return fs::u8path(configured);
    return fs::absolute(fs::u8path(program)).parent_path() / "checks";
}
cv::Point2d cornerSource(const Document &document, int corner) {
    for (const auto &control : document.pages.front().controls)
        if (control.music_corner == corner)
            return pageToSource(document, 0, control.position);
    throw std::runtime_error("a perspective rectangle corner went missing");
}

void writeMultiPageFixture(const fs::path &path, const std::vector<cv::Mat> &frames) {
    std::unique_ptr<TIFF, decltype(&TIFFClose)> tiff(TIFFOpen(path.string().c_str(), "w"),
                                                     TIFFClose);
    require(bool(tiff), "cannot create multi-page TIFF fixture");
    for (std::size_t frame = 0; frame < frames.size(); ++frame) {
        cv::Mat rgb;
        cv::cvtColor(frames[frame], rgb, cv::COLOR_BGR2RGB);
        TIFFSetField(tiff.get(), TIFFTAG_IMAGEWIDTH, uint32_t(rgb.cols));
        TIFFSetField(tiff.get(), TIFFTAG_IMAGELENGTH, uint32_t(rgb.rows));
        TIFFSetField(tiff.get(), TIFFTAG_SAMPLESPERPIXEL, 3);
        TIFFSetField(tiff.get(), TIFFTAG_BITSPERSAMPLE, 8);
        TIFFSetField(tiff.get(), TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_RGB);
        TIFFSetField(tiff.get(), TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
        TIFFSetField(tiff.get(), TIFFTAG_COMPRESSION, COMPRESSION_LZW);
        TIFFSetField(tiff.get(), TIFFTAG_ROWSPERSTRIP, 32);
        TIFFSetField(tiff.get(), TIFFTAG_SUBFILETYPE, FILETYPE_PAGE);
        TIFFSetField(tiff.get(), TIFFTAG_PAGENUMBER, uint16_t(frame), uint16_t(frames.size()));
        for (int row = 0; row < rgb.rows; ++row)
            require(TIFFWriteScanline(tiff.get(), rgb.ptr(row), row, 0) >= 0,
                    "cannot write multi-page TIFF fixture");
        require(TIFFWriteDirectory(tiff.get()) == 1, "cannot finish TIFF fixture page");
    }
}

void checkRenderCacheControlIdentity() {
    Document document;
    document.pages.resize(1);
    auto &page = document.pages.front();
    page.controls = {{1, {.5, .5}, {.6, .5}, true},
                     {2, {0., 0.}, {0., 0.}},
                     {3, {1., 0.}, {1., 0.}},
                     {4, {1., 1.}, {1., 1.}},
                     {5, {0., 1.}, {0., 1.}}};
    const auto before = detail::preparedProjection(document, 0);
    page.controls[1].marker = true;
    const auto after = detail::preparedProjection(document, 0);
    const detail::PageProjection expected(page);
    double changed = 0.;
    for (int row = 0; row <= 8; ++row)
        for (int column = 0; column <= 8; ++column) {
            const cv::Point2d point(column / 8., row / 8.);
            require(cv::norm(after->forward(point) - expected.forward(point)) < 1e-12,
                    "a marker change reused stale interpolation constraints");
            changed = std::max(changed, cv::norm(before->forward(point) - expected.forward(point)));
        }
    require(changed > 1e-6, "the render-cache fixture does not exercise marker support");
}

void checkOrnamentalTitleGeometry() {
    cv::Mat image(1000, 750, CV_8UC1, cv::Scalar(55));
    cv::rectangle(image, {40, 40}, {710, 960}, cv::Scalar(235), cv::FILLED);
    const std::vector<cv::Point> ornament = {{140, 140}, {610, 140}, {610, 300}, {465, 300},
                                             {465, 830}, {285, 830}, {285, 300}, {140, 300}};
    cv::polylines(image, ornament, true, cv::Scalar(25), 3);
    const auto fitted = fitDocument(image, false);
    require(fitted.second.reference_boundary == "paper edges",
            "a connected title ornament was mistaken for a rectangular frame");
    require(cv::norm(fitted.first.rotation - cv::Matx33d::eye()) < .01,
            "a flat ornamental title acquired false perspective");
}

void checkBookOutlineOnDesk() {
    cv::Mat image(1000, 1400, CV_8UC1, cv::Scalar(150));
    image.rowRange(800, 1000).setTo(40);
    cv::rectangle(image, {150, 200}, {1250, 700}, cv::Scalar(215), cv::FILLED);
    cv::rectangle(image, {150, 200}, {1250, 700}, cv::Scalar(60), 3);
    for (int baseline = 300; baseline <= 600; baseline += 60)
        for (int x = 760; x + 7 <= 1210; x += 16) {
            cv::line(image, {x, baseline - 12}, {x, baseline}, 25, 2);
            cv::line(image, {x + 6, baseline - 12}, {x + 6, baseline}, 25, 2);
            cv::line(image, {x, baseline - 6}, {x + 6, baseline - 6}, 25, 2);
        }
    require(fitDocument(image, false).second.reference_boundary != "printed border",
            "the outline of a book on a desk was taken for a printed frame");
}

void checkCompactGuideGeometry() {
    cv::Mat page(1400, 1000, CV_8UC1, cv::Scalar(235));
    const auto row = [&](int left, int right, int baseline) {
        const int glyphs = (right - left) / 16 + 1;
        for (int i = 0; i < glyphs; ++i) {
            const int x = cvRound(left + (right - left - 7.) * i / (glyphs - 1));
            cv::line(page, {x, baseline - 12}, {x, baseline}, 25, 2);
            cv::line(page, {x + 6, baseline - 12}, {x + 6, baseline}, 25, 2);
            cv::line(page, {x, baseline - 6}, {x + 6, baseline - 6}, 25, 2);
        }
    };
    row(250, 750, 300);
    const cv::Point center(500, 560);
    for (int i : {-1, 1})
        for (int j : {-1, 1})
            cv::circle(page, center + cv::Point(i, j) * 60, 55, 30, 10, cv::LINE_AA);
    cv::fillConvexPoly(page,
                       std::vector<cv::Point>{center + cv::Point(0, -20), center + cv::Point(20, 0),
                                              center + cv::Point(0, 20),
                                              center + cv::Point(-20, 0)},
                       30, cv::LINE_AA);
    for (int i = 0; i < 4; ++i)
        row(380, 620, 1000 + 26 * i);
    row(440, 560, 1104);
    const double focal = std::max(page.cols, page.rows);
    const cv::Point2d middle(page.cols / 2., page.rows / 2.);
    cv::Matx33d rotation;
    cv::Rodrigues(cv::Vec3d(.05, .14, .02), rotation);
    const cv::Matx33d camera(focal, 0., middle.x, 0., focal, middle.y, 0., 0., 1.);
    const cv::Matx33d plane(rotation(0, 0), rotation(0, 1), 0., rotation(1, 0), rotation(1, 1), 0.,
                            rotation(2, 0), rotation(2, 1), focal);
    const cv::Matx33d centered(1., 0., -middle.x, 0., 1., -middle.y, 0., 0., 1.);
    const cv::Matx33d homography = camera * plane * centered;
    cv::Mat view;
    cv::warpPerspective(page, view, homography, page.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                        235);
    const auto fitted = fitDocument(view, false);
    const auto &model = fitted.first;
    const auto lean = [&](cv::Point2d top, cv::Point2d bottom) {
        std::vector<cv::Point2d> source;
        cv::perspectiveTransform(std::vector<cv::Point2d>{top, bottom}, source, homography);
        const auto flat = model.inverse(source);
        return std::atan2(flat[0].x - flat[1].x, flat[1].y - flat[0].y) * 180. / CV_PI;
    };
    require(std::abs(lean({380, 988}, {380, 1078})) < .25 &&
                std::abs(lean({620, 988}, {620, 1078})) < .25,
            "the justified imprint's edges were not made vertical");
    require(std::abs(lean({500, 440}, {500, 680})) < .25,
            "the square ornament's axis was not made vertical");
}

void checkTypeAroundMusic() {
    for (int count : {2, 14}) {
        InputImage input;
        auto &page = input.bgr;
        page = cv::Mat(2000, 1500, CV_8UC3, cv::Scalar::all(240));
        for (int n = 0; n < 6; ++n) {
            const int y = 460 + n * 192;
            for (int k = 0; k < 5; ++k)
                cv::line(page, {100, y + k * 15}, {1400, y + k * 15}, cv::Scalar::all(30), 2);
            for (int x : {100, 443, 900, 1400})
                cv::line(page, {x, y}, {x, y + 60}, cv::Scalar::all(30), 3);
        }
        for (int i = 0; i < count; ++i) {
            const int y = i < count / 2 ? 60 + i * 51 : 1910 - (count - i - 1) * 51;
            cv::putText(page, "GENERAL MUSIC PUBLISHING COMPANY", {192, y},
                        cv::FONT_HERSHEY_SIMPLEX, 1.6, cv::Scalar::all(24), 3, cv::LINE_AA);
        }
        const auto document = openDocument(std::move(input), "mixed-type.png", {});
        const auto &p = document.pages.at(0);
        require(p.staves.size() == 6 && p.model.diagnostics.contains("mixed_page") == (count > 2),
                "the gap across a score counted as text line spacing");
    }
}

void checkStavesLeavingThePhotograph() {
    cv::Mat page(1500, 1600, CV_8UC3, cv::Scalar::all(235));
    for (int staff = 0; staff < 6; ++staff) {
        const int top = 200 + staff * 200;
        for (int line = 0; line < 5; ++line)
            cv::line(page, {0, top + line * 16}, {page.cols - 1, top + line * 16},
                     cv::Scalar::all(40), 2, cv::LINE_AA);
        for (int x = 300; x < page.cols; x += 400)
            cv::line(page, {x, top}, {x, top + 64}, cv::Scalar::all(40), 2, cv::LINE_AA);
    }
    const cv::Size frame(1100, 1300);
    const double focal = std::max(frame.width, frame.height);
    cv::Matx33d rotation;
    cv::Rodrigues(cv::Vec3d(0., .15, 0.), rotation);
    const cv::Matx33d camera(focal, 0., frame.width / 2., 0., focal, frame.height / 2., 0., 0., 1.);
    const cv::Matx33d plane(rotation(0, 0), rotation(0, 1), 0., rotation(1, 0), rotation(1, 1), 0.,
                            rotation(2, 0), rotation(2, 1), focal);
    const cv::Matx33d centered(1., 0., -page.cols / 2., 0., 1., -page.rows / 2., 0., 0., 1.);
    const cv::Matx33d homography = camera * plane * centered;
    InputImage input;
    cv::warpPerspective(page, input.bgr, homography, frame, cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                        cv::Scalar::all(235));
    const auto document = openDocument(std::move(input), "close-view.png", {});
    require(document.pages.size() == 1 &&
                document.pages[0].model.diagnostics.value("mode", "") == "music",
            "a close view of staves without ends was not fitted as music");
    const auto &model = document.pages[0].model;
    const auto flattened = [&](std::vector<cv::Point2d> points) {
        cv::perspectiveTransform(points, points, homography);
        return model.inverse(points);
    };
    for (int staff = 0; staff < 6; ++staff) {
        const double top = 200 + staff * 200;
        std::vector<cv::Point2d> first, last;
        for (double x = 450; x <= 1150; x += 100) {
            first.emplace_back(x, top);
            last.emplace_back(x, top + 64);
        }
        const auto upper = flattened(first), lower = flattened(last);
        const double near = lower.front().y - upper.front().y,
                     far = lower.back().y - upper.back().y;
        double low = upper[0].y, high = low;
        for (const auto &point : upper) {
            low = std::min(low, point.y);
            high = std::max(high, point.y);
        }
        require(high - low < .1 * near / 4., "a staff line without ends was left sloping");
        require(std::abs(far - near) < .03 * near, "a staff without ends was left converging");
    }
    const auto rule = flattened({{700, 600}, {700, 664}});
    require(std::abs(rule[0].x - rule[1].x) < .02 * (rule[1].y - rule[0].y),
            "a barline in a close view was left leaning");
}

void checkMixedSpreadRetry(const fs::path &folder) {
    cv::Mat image(680, 1000, CV_8UC3, cv::Scalar::all(70));
    const std::vector<cv::Point> contour = {{80, 130},  {470, 80},  {500, 105},
                                            {530, 92},  {930, 105}, {950, 610},
                                            {510, 600}, {480, 615}, {70, 610}};
    cv::fillPoly(image, std::vector<std::vector<cv::Point>>{contour}, cv::Scalar::all(230));
    for (int y = 0; y < image.rows; ++y)
        for (int x = 0; x < 500; ++x)
            if (image.at<cv::Vec3b>(y, x)[0] == 230) {
                const auto value = static_cast<uchar>(230 - 60 * std::exp(-(500. - x) / 22.));
                image.at<cv::Vec3b>(y, x) = cv::Vec3b(value, value, value);
            }
    const auto blank_sheets = image.clone();
    for (int staff = 0; staff < 9; ++staff)
        for (int line = 0; line < 5; ++line)
            cv::line(image, {120, 175 + staff * 42 + line * 6}, {445, 175 + staff * 42 + line * 6},
                     cv::Scalar::all(25), 1);
    cv::rectangle(image, {570, 140}, {910, 565}, cv::Scalar::all(25), 2);
    for (int row = 0; row < 7; ++row)
        cv::putText(image, "TITLE PAGE", {610, 205 + row * 45}, cv::FONT_HERSHEY_SIMPLEX, .6,
                    cv::Scalar::all(25), 1, cv::LINE_AA);
    const auto source = folder / "mixed-spread.tif";
    writeTiff(source, image, {});
    AnalysisOptions automatic;
    automatic.crinkled = false;
    ProjectImage project_image(std::make_shared<Document>(openDocument(source, automatic)));
    require(project_image.document->pages.size() == 2, "mixed spread did not produce two pages");
    require(project_image.document->pages[0].model.diagnostics.at("mode") == "music" &&
                project_image.document->pages[1].model.diagnostics.at("mode") == "document",
            "mixed spread did not select music and document geometry independently");
    const auto right_diagnostics = project_image.document->pages[1].model.diagnostics;
    const auto right_controls = project_image.document->pages[1].controls.size();
    auto music_only = automatic;
    music_only.music = true;
    music_only.analysis_size = 800;
    reanalyzeProjectPage(project_image, 0, music_only);
    require(project_image.document->pages[0].model.diagnostics.at("mode") == "music" &&
                project_image.document->pages[1].model.diagnostics == right_diagnostics &&
                project_image.document->pages[1].controls.size() == right_controls,
            "retrying music on one page reanalyzed the title page");
    require(project_image.document->pages[0].model.diagnostics.contains("input_quarter_turns"),
            "a one-side retry did not report the input rotation");
    const auto &music_page = project_image.document->pages[0];
    const auto sameControls = [](const std::vector<ControlPoint> &first,
                                 const std::vector<ControlPoint> &second) {
        return std::equal(first.begin(), first.end(), second.begin(), second.end(),
                          [](const ControlPoint &one, const ControlPoint &other) {
                              return one.id == other.id && one.anchor == other.anchor &&
                                     one.position == other.position;
                          });
    };
    auto title_retry = project_image;
    reanalyzeProjectPage(title_retry, 1, music_only);
    const auto &title = title_retry.document->pages[1].model.diagnostics;
    require(title.at("mode") == "document" && title.contains("music_not_found") &&
                title_retry.document->pages[0].model.diagnostics == music_page.model.diagnostics &&
                sameControls(title_retry.document->pages[0].controls, music_page.controls),
            "Music on a title page facing music was not corrected as without music, or "
            "changed the music page");
    auto non_music = automatic;
    non_music.music = false;
    reanalyzeProjectPage(title_retry, 0, non_music);
    require(title_retry.document->pages[0].staves.empty(),
            "a page given Non-music kept its staves");
    const auto before_failed_retry = title_retry.document;
    bool failed_retry = false;
    try {
        reanalyzeProjectPage(title_retry, 1, music_only);
    } catch (const NoMusicDetected &) {
        failed_retry = true;
    }
    require(failed_retry && title_retry.document == before_failed_retry,
            "failed page retry changed the existing document");
    const auto before_cancelled_retry = project_image.document;
    PipelineCallbacks cancelled;
    cancelled.cancelled = [] { return true; };
    bool cancelled_retry = false;
    try {
        reanalyzeProjectPage(project_image, 0, automatic, cancelled);
    } catch (const OperationCancelled &) {
        cancelled_retry = true;
    }
    require(cancelled_retry && project_image.document == before_cancelled_retry,
            "cancelled page retry changed the existing document");
    for (const auto &damaged :
         {json::array({"left", 0, 500, 680}), json::array({1e300, 0, 2e300, 680}),
          json::array({-1e300, 0, -1e299, 680}), json::array({5000, 0, 6000, 680}),
          json::array({0, 0}), json("region")}) {
        auto damaged_image = project_image;
        auto document = std::make_shared<Document>(*project_image.document);
        document->pages[1].model.diagnostics["source_region"] = damaged;
        damaged_image.document = std::move(document);
        reanalyzeProjectPage(damaged_image, 1, automatic);
        const auto size = analysisSize(*damaged_image.document);
        const auto &region = damaged_image.document->pages[1].model.diagnostics.at("source_region");
        require(damaged_image.document->pages.size() == 2 && region.is_array() &&
                    region.size() == 4 &&
                    std::all_of(region.begin(), region.end(),
                                [](const json &value) { return value.is_number(); }) &&
                    region.at(0).get<double>() >= 0 && region.at(2).get<double>() <= size.width &&
                    region.at(2).get<double>() - region.at(0).get<double>() > size.width / 4.,
                "a page with a damaged saved region (" + damaged.dump() +
                    ") was not refitted through the whole photograph");
        require(damaged_image.document->pages[0].model.diagnostics ==
                    project_image.document->pages[0].model.diagnostics,
                "the refit of a page with a damaged saved region changed its neighbour");
    }
    auto reoriented = music_only;
    reoriented.orientation = music_only.orientation ? std::nullopt : std::optional<int>(0);
    reanalyzeProjectPage(project_image, 0, reoriented);
    require(project_image.page_analysis.at(1).music == automatic.music &&
                project_image.page_analysis.at(1).orientation == reoriented.orientation &&
                project_image.document->pages[0].model.diagnostics.at("mode") == "music" &&
                project_image.document->pages[1].model.diagnostics.at("mode") == "document",
            "an orientation retry imposed one page's settings on its neighbour");

    auto narrow_score = image.clone();
    blank_sheets(cv::Rect(0, 0, 500, image.rows))
        .copyTo(narrow_score(cv::Rect(0, 0, 500, image.rows)));
    for (int staff = 0; staff < 9; ++staff)
        for (int line = 0; line < 5; ++line)
            cv::line(narrow_score, {150, 175 + staff * 42 + line * 6},
                     {320, 175 + staff * 42 + line * 6}, cv::Scalar::all(25), 1);
    const auto narrow_source = folder / "narrow-score-spread.tif";
    writeTiff(narrow_source, narrow_score, {});
    const auto narrow = openDocument(narrow_source, automatic);
    require(narrow.pages.size() == 2 && narrow.pages[0].model.diagnostics.at("mode") == "music",
            "a narrow genuine score was mistaken for a miniature advertisement");
    blank_sheets(cv::Rect(0, 0, 500, image.rows)).copyTo(image(cv::Rect(0, 0, 500, image.rows)));
    const auto blank_source = folder / "blank-facing-title.tif";
    writeTiff(blank_source, image, {});
    const auto blank_facing = openDocument(blank_source, automatic);
    require(blank_facing.pages.size() == 2 &&
                blank_facing.pages[0].model.diagnostics.at("mode") == "passthrough" &&
                blank_facing.pages[0].model.diagnostics.at("reason") == "blank" &&
                blank_facing.pages[1].model.diagnostics.at("mode") == "document",
            "an unprinted facing page lost its independent page identity");
    const auto &blank_model = blank_facing.pages[0].model;
    const auto reference = blank_model.music_bounds;
    const auto center = blank_model.forward(
        {(reference[0] + reference[2]) * .5, (reference[1] + reference[3]) * .5});
    require(center.x < blank_facing.gray.cols * .5,
            "blank-page reference area includes its printed neighbour");
    for (const auto *crop_type : {"tight", "loose"}) {
        RenderOptions crop;
        crop.width = 700;
        crop.crop = crop_type;
        const auto canvas = planCanvas(blank_facing, 0, crop);
        require(!canvas.crop.is_null(), "blank facing-page crop was not identified");
        const auto crop_center =
            canvas.origin + cv::Point2d((canvas.size.width - 1) / (2 * canvas.ppu),
                                        (canvas.size.height - 1) / (2 * canvas.yppu));
        require(pageToSource(blank_facing, 0, crop_center).x < image.cols * .5,
                "blank facing-page crop targeted its printed neighbour");
    }
    const auto empty_spread_source = folder / "both-pages-blank.tif";
    writeTiff(empty_spread_source, blank_sheets, {});
    const auto empty_spread = openDocument(empty_spread_source, automatic);
    require(empty_spread.pages.size() == 2 &&
                empty_spread.pages[0].model.diagnostics.at("reason") == "blank" &&
                empty_spread.pages[1].model.diagnostics.at("reason") == "blank",
            "content assessment concealed a physically visible blank spread");
}

void checkMusicInsetRouting(const fs::path &folder) {
    cv::Mat image(1000, 700, CV_8UC3, cv::Scalar::all(65));
    cv::rectangle(image, {45, 40}, {655, 960}, cv::Scalar::all(235), cv::FILLED);
    cv::rectangle(image, {70, 65}, {630, 935}, cv::Scalar::all(25), 2);
    cv::putText(image, "MUSIC CATALOGUE", {110, 125}, cv::FONT_HERSHEY_SIMPLEX, .9,
                cv::Scalar::all(25), 2, cv::LINE_AA);
    for (int staff = 0; staff < 7; ++staff)
        for (int line = 0; line < 5; ++line)
            cv::line(image, {100, 220 + staff * 85 + line * 6}, {295, 220 + staff * 85 + line * 6},
                     cv::Scalar::all(25), 1);
    for (int row = 0; row < 14; ++row)
        cv::putText(image, "SHEET MUSIC", {350, 220 + row * 43}, cv::FONT_HERSHEY_SIMPLEX, .55,
                    cv::Scalar::all(25), 1, cv::LINE_AA);
    const auto source = folder / "music-inset.tif";
    writeTiff(source, image, {});
    AnalysisOptions automatic;
    automatic.crinkled = false;
    const auto catalogue = openDocument(source, automatic);
    require(catalogue.pages.size() == 1 &&
                catalogue.pages.front().model.diagnostics.at("mode") == "document" &&
                catalogue.pages.front().model.diagnostics.value("music_inset", false),
            "a miniature score overrode the enclosing catalogue geometry");
    auto music_only = automatic;
    music_only.music = true;
    const auto forced = openDocument(source, music_only);
    require(forced.pages.size() == 1 &&
                forced.pages.front().model.diagnostics.at("mode") == "music",
            "explicit music mode was overridden by document inset detection");

    cv::Mat framed_page(1000, 700, CV_8UC3, cv::Scalar::all(65));
    cv::rectangle(framed_page, {45, 40}, {655, 960}, cv::Scalar::all(235), cv::FILLED);
    cv::rectangle(framed_page, {70, 65}, {630, 935}, cv::Scalar::all(25), 1);
    auto framed_score = [&](int left, int right, const std::string &name) {
        auto fixture = framed_page.clone();
        for (int staff = 0; staff < 7; ++staff)
            for (int line = 0; line < 5; ++line)
                cv::line(fixture, {left, 220 + staff * 85 + line * 6},
                         {right, 220 + staff * 85 + line * 6}, cv::Scalar::all(25), 1);
        const auto path = folder / name;
        writeTiff(path, fixture, {});
        return path;
    };
    const auto sparse_source = framed_score(400, 595, "framed-sparse-inset.tif");
    const auto sparse_inset = openDocument(sparse_source, automatic);
    require(sparse_inset.pages.size() == 1 &&
                sparse_inset.pages.front().model.diagnostics.at("mode") == "document" &&
                sparse_inset.pages.front().model.diagnostics.value("music_inset", false) &&
                sparse_inset.pages.front().model.diagnostics.value("music_inset_evidence", "") ==
                    "enclosing printed frame and inset placement" &&
                sparse_inset.pages.front().evidence &&
                sparse_inset.pages.front().evidence->reference_boundary == "printed border",
            "a sparse miniature score overrode its enclosing printed frame");
    const auto sparse_forced = openDocument(sparse_source, music_only);
    require(sparse_forced.pages.size() == 1 &&
                sparse_forced.pages.front().model.diagnostics.at("mode") == "music",
            "explicit music mode was overridden for a sparse framed inset");
    const auto centered_source = framed_score(252, 447, "framed-narrow-score.tif");
    const auto centered_score = openDocument(centered_source, automatic);
    require(centered_score.pages.size() == 1 &&
                centered_score.pages.front().model.diagnostics.at("mode") == "music",
            "a centered narrow score was mistaken for a framed advertisement inset");

    auto title = [&](int inset, const std::string &name) {
        auto fixture = framed_page.clone();
        for (int line = 0; line < 5; ++line) {
            const int y = 65 + inset + line * 6;
            for (int at : {y, 1000 - y})
                cv::line(fixture, {70, at}, {630, at}, cv::Scalar::all(25), 1);
            cv::line(fixture, {180, 680 + line * 9}, {520, 680 + line * 9}, cv::Scalar::all(25), 1);
        }
        for (int i = 0; i < 8; ++i)
            cv::putText(fixture, "MUSIC FOR VOICE", {168, 260 + i * 48}, cv::FONT_HERSHEY_SIMPLEX,
                        1.2, cv::Scalar::all(25), 2, cv::LINE_AA);
        const auto path = folder / name;
        writeTiff(path, fixture, {});
        return path;
    };
    const auto ruled = title(0, "ruled-title.tif");
    const auto cover = openDocument(ruled, automatic);
    require(cover.pages.size() == 1 &&
                cover.pages.front().model.diagnostics.value("ruled_text_frame", false),
            "parallel border rules displaced title geometry");
    const auto interior = openDocument(title(80, "interior-staves.tif"), automatic);
    require(interior.pages.size() == 1 &&
                !interior.pages.front().model.diagnostics.value("ruled_text_frame", false),
            "interior staves were mistaken for a printed frame");
}

void checkMusicSideBend(const Document &automatic) {
    const auto bounds = automatic.pages.at(0).model.music_bounds;
    const cv::Point2d middle((bounds[0] + bounds[2]) / 2, bounds[1]);
    const auto target = middle - cv::Point2d(0, .02 * (bounds[3] - bounds[1]));
    const auto target_source = pageToSource(automatic, 0, target);
    const std::array<cv::Point2d, 2> corners = {cv::Point2d(bounds[0], bounds[1]),
                                                cv::Point2d(bounds[2], bounds[1])};
    const std::array<cv::Point2d, 2> corner_sources = {pageToSource(automatic, 0, corners[0]),
                                                       pageToSource(automatic, 0, corners[1])};
    const auto side_points = [&](const Document &document) {
        std::size_t count = 0;
        for (const auto &control : document.pages[0].controls)
            count += control.guide_id >= 0 && control.edited &&
                     std::abs(control.position.y - bounds[1]) < 1e-9;
        return count;
    };
    auto bent = automatic;
    bendMusicSide(bent, 0, 0, middle, target);
    require(side_points(bent) == 3,
            "bending a side did not place one point on it, beside its guide's ends");
    require(cv::norm(pageToSource(bent, 0, middle) - target_source) < 1e-4,
            "bending a side did not bring the music's edge onto it");
    for (int corner = 0; corner < 2; ++corner)
        require(cv::norm(pageToSource(bent, 0, corners[corner]) - corner_sources[corner]) < 1e-4,
                "bending a side moved its corners");
    auto again = bent;
    bendMusicSide(again, 0, 0, middle, middle);
    require(side_points(again) == 3 &&
                cv::norm(pageToSource(again, 0, middle) - target_source) < 1e-4,
            "a drag begun on a side's point did not move it, keeping the first bend");
    {
        const auto along = (corners[1] - corners[0]) * .1;
        auto sideways = automatic;
        bendMusicSide(sideways, 0, 0, middle, target + along);
        auto across = automatic;
        bendMusicSide(across, 0, 0, middle + along, target + along);
        require(cv::norm(pageToSource(sideways, 0, middle + along) -
                         pageToSource(automatic, 0, target + along)) < 1e-4,
                "a side dragged also along it did not bring the content straight across onto it");
        for (const auto &point :
             {middle, middle + along, corners[0] + (corners[1] - corners[0]) * .25})
            require(cv::norm(pageToSource(sideways, 0, point) - pageToSource(across, 0, point)) <
                        1e-6,
                    "a side dragged also along it bent the page otherwise than one dragged "
                    "straight out from across the drop");
    }
    {
        auto twice = bent;
        const auto quarter = corners[0] + (corners[1] - corners[0]) * .25;
        const auto quarter_target = quarter - cv::Point2d(0, .01 * (bounds[3] - bounds[1]));
        const auto quarter_source = pageToSource(bent, 0, quarter_target);
        bendMusicSide(twice, 0, 0, quarter, quarter_target);
        require(side_points(twice) == 4 &&
                    cv::norm(pageToSource(twice, 0, quarter) - quarter_source) < 1e-4 &&
                    cv::norm(pageToSource(twice, 0, middle) - target_source) < 1e-4,
                "a second drag on a side did not add its point, keeping the first");
        auto removed = bent;
        for (const auto &control : bent.pages[0].controls)
            if (control.rectangle_side == 0 && cv::norm(control.position - middle) < 1e-9)
                removeControlPoint(removed, 0, control.id);
        require(side_points(removed) == 0 &&
                    std::none_of(removed.pages[0].controls.begin(), removed.pages[0].controls.end(),
                                 [](const auto &control) { return control.rectangle_side >= 0; }),
                "removing a side's only point left its guide");
    }
    {
        auto straightened = bent;
        const auto guide =
            std::find_if(bent.pages[0].controls.begin(), bent.pages[0].controls.end(),
                         [](const auto &control) { return control.rectangle_side == 0; });
        require(guide != bent.pages[0].controls.end(), "the bent side has no guide");
        straightenGuide(straightened, 0, guide->guide_id);
        require(side_points(straightened) == 0, "straightening a perspective side kept its guide");
        for (int corner = 0; corner < 2; ++corner)
            require(cv::norm(pageToSource(straightened, 0, corners[corner]) -
                             corner_sources[corner]) < 1e-4,
                    "straightening a perspective side changed its endpoint content");
        require(cv::norm(pageToSource(straightened, 0, middle) -
                         pageToSource(automatic, 0, middle)) < 1e-4,
                "straightening a perspective side retained its bend");
    }
    const double width = bounds[2] - bounds[0], height = bounds[3] - bounds[1];
    std::uint64_t middle_point = 0;
    for (const auto &control : bent.pages[0].controls)
        if (control.rectangle_side == 0 && cv::norm(control.position - middle) < 1e-9)
            middle_point = control.id;
    require(middle_point != 0, "a bent side has no point at its middle");
    const auto bendContent = [&](const Document &document) {
        for (const auto &control : document.pages[0].controls)
            if (control.id == middle_point) {
                require(std::abs(control.position.y - bounds[1]) < 1e-9,
                        "a bent side's point left the side");
                return pageToSource(document, 0, control.position);
            }
        throw std::runtime_error("a bent side lost its middle point");
    };
    const auto cornerHandle = [](const Document &document, int corner) {
        for (const auto &control : document.pages[0].controls)
            if (control.music_corner == corner)
                return control.id;
        throw std::runtime_error("the music page has no corner handle");
    };
    const auto moveCorner = [&](Document &document, int corner) {
        const auto target =
            corners[corner] + cv::Point2d((corner ? .015 : -.015) * width, -.015 * height);
        const auto content = pageToSource(document, 0, target);
        moveControlPoint(document, 0, cornerHandle(document, corner), target);
        require(cv::norm(pageToSource(document, 0, corners[corner]) - content) < 1e-6,
                "a corner moved after its side was bent did not bring its content to the corner");
    };
    for (int corner = 0; corner < 2; ++corner) {
        auto document = bent;
        moveCorner(document, corner);
        require(cv::norm(bendContent(document) - bendContent(bent)) < 1e-4,
                "a corner moved after a bend lost the bend");
    }
    {
        auto document = bent;
        const cv::Point2d right(bounds[2], (bounds[1] + bounds[3]) / 2);
        bendMusicSide(document, 0, 1, right, right + cv::Point2d(.01 * width, 0));
        moveCorner(document, 1);
    }
    {
        auto document = automatic;
        moveCorner(document, 0);
        bendMusicSide(document, 0, 0, middle, target);
        resetControlPoint(document, 0, cornerHandle(document, 0));
        require(!musicCornerCorrected(document, 0, 0) &&
                    cv::norm(pageToSource(document, 0, corners[0]) - corner_sources[0]) < 1e-6,
                "a corner reset after its side was bent did not return to its content");
    }
}

void checkGuideResets(const Document &automatic) {
    std::map<int, std::vector<ControlPoint>> lines;
    for (const auto &control : automatic.pages[0].controls)
        if (control.guide_id >= 0)
            lines[control.guide_id].push_back(control);
    int line = -1;
    for (const auto &[guide, members] : lines)
        if (line < 0 && members.size() >= 5 && members.size() <= 20)
            line = guide;
    require(line >= 0, "the document has no line of observations to reset");
    const auto observed = lines[line];
    const auto observedLine = [&](const Document &document) {
        std::size_t members = 0;
        for (const auto &control : document.pages[0].controls)
            if (control.guide_id == line) {
                ++members;
                const auto found =
                    std::find_if(observed.begin(), observed.end(),
                                 [&](const ControlPoint &other) { return other.id == control.id; });
                if (found == observed.end() || control.edited ||
                    cv::norm(control.anchor - found->anchor) > 1e-9)
                    return false;
            }
        return members == observed.size();
    };
    require(!guideResettable(automatic, 0, line), "an untouched line of observations can be reset");
    {
        auto document = automatic;
        removeGuide(document, 0, line);
        const auto &left = document.pages[0].controls;
        require(left.size() + observed.size() == automatic.pages[0].controls.size() &&
                    std::none_of(left.begin(), left.end(),
                                 [&](const auto &control) { return control.guide_id == line; }),
                "deleting a line of observations left its handles, or took others");
    }
    {
        auto document = automatic;
        const auto handle = observed[observed.size() / 2];
        moveControlPoint(document, 0, handle.id, handle.position + cv::Point2d(.002, .002));
        require(guideResettable(document, 0, line),
                "a line of observations with a handle moved off it cannot be reset");
        resetControlPoint(document, 0, handle.id);
        require(observedLine(document) && automaticControlPoints(document, 0),
                "a moved observation, reset, did not return to its line");
    }
    {
        auto document = automatic;
        straightenGuide(document, 0, line);
        std::vector<ControlPoint> endpoints;
        for (const auto &control : document.pages[0].controls)
            if (control.guide_id == line)
                endpoints.push_back(control);
        require(endpoints.size() == 2, "straightening observations kept interior handles");
        const auto a = observed[2].position, b = observed[3].position;
        addGuidePoint(document, 0, line, (a + b) * .5 + cv::Point2d(0, .001));
        removeControlPoint(document, 0, endpoints.front().id);
        require(guideResettable(document, 0, line), "a straightened line cannot be reset");
        resetGuide(document, 0, line);
        require(observedLine(document) && !guideResettable(document, 0, line),
                "resetting a straightened line did not return it to its observations");
    }
    {
        auto document = automatic;
        straightenGuide(document, 0, line);
        const auto endpoint =
            std::find_if(document.pages[0].controls.begin(), document.pages[0].controls.end(),
                         [&](const auto &point) { return point.guide_id == line; });
        require(endpoint != document.pages[0].controls.end(), "straightening removed the guide");
        resetControlPoint(document, 0, endpoint->id);
        for (const auto &control : document.pages[0].controls)
            require(control.guide_id != line || !control.edited,
                    "resetting an endpoint left a straight guide of one point");
        require(guideResettable(document, 0, line),
                "the removed interior observations cannot be restored after resetting an endpoint");
        resetGuide(document, 0, line);
        require(observedLine(document),
                "resetting the guide did not restore observations after its endpoint reset");
    }
    {
        auto document = automatic;
        const auto bounds = document.pages[0].model.music_bounds;
        const double x = bounds[0] + .3 * (bounds[2] - bounds[0]);
        const int drawn = addGuide(document, 0, {x, bounds[1] + .2 * (bounds[3] - bounds[1])},
                                   {x, bounds[1] + .6 * (bounds[3] - bounds[1])}, 0);
        bool refused = false;
        try {
            resetGuide(document, 0, drawn);
        } catch (const std::invalid_argument &) {
            refused = true;
        }
        require(refused && !guideResettable(document, 0, drawn),
                "a guide the user drew was taken for a line of observations");
        std::uint64_t point = 0;
        for (const auto &control : document.pages[0].controls)
            if (control.guide_id == drawn)
                point = control.id;
        resetControlPoint(document, 0, point);
        for (const auto &control : document.pages[0].controls)
            require(control.guide_id != drawn || (!control.edited && control.marker),
                    "resetting one of a drawn guide's two points left the other a line of one");
    }
    const auto bounds = automatic.pages[0].model.music_bounds;
    const double width = bounds[2] - bounds[0], height = bounds[3] - bounds[1];
    {
        auto document = automatic;
        const int last = lines.rbegin()->first;
        removeGuide(document, 0, last);
        const double y = bounds[1] + .95 * height;
        const int drawn =
            addGuide(document, 0, {bounds[0] + .2 * width, y}, {bounds[0] + .6 * width, y}, 1);
        bool refused = false;
        try {
            resetGuide(document, 0, drawn);
        } catch (const std::invalid_argument &) {
            refused = true;
        }
        require(drawn != last && refused && !guideResettable(document, 0, drawn),
                "a guide drawn after a line of observations was removed was taken for it");
    }
    {
        auto document = automatic;
        const auto top = std::max_element(
            document.pages[0].controls.begin(), document.pages[0].controls.end(),
            [](const ControlPoint &a, const ControlPoint &b) { return a.id < b.id; });
        const auto removed = top->id;
        const int top_line = top->guide_id;
        require(top_line >= 0, "the last observation is on no line");
        removeControlPoint(document, 0, removed);
        const auto added =
            addControlPoint(document, 0, {bounds[0] + .5 * width, bounds[1] + .05 * height});
        require(added != removed && guideResettable(document, 0, top_line),
                "a control point added after an observation was removed took its id");
        resetGuide(document, 0, top_line);
        require(!guideResettable(document, 0, top_line),
                "a line reset after one of its observations was removed stayed resettable");
    }
}

void checkClearedCorner(const fs::path &work) {
    AnalysisOptions options;
    options.crinkled = false;
    auto document = openDocument(work / "synthetic/flat_perspective/input.tif", options);
    if (!perspectiveRectangleShown(document, 0))
        addPerspectiveRectangle(document, 0);
    const auto bounds = document.pages[0].model.music_bounds;
    const double width = bounds[2] - bounds[0], height = bounds[3] - bounds[1];
    std::uint64_t corner = 0;
    for (const auto &control : document.pages[0].controls)
        if (control.music_corner == 1)
            corner = control.id;
    moveControlPoint(document, 0, corner, {bounds[2] - .4 * width, bounds[1] + .2 * height});
    const auto placed = cornerSource(document, 1);
    clearControlPoints(document, 0);
    const auto &controls = document.pages[0].controls;
    require(controls.size() == 4 && document.pages[0].keystone &&
                musicCornerCorrected(document, 0, 1) &&
                std::all_of(controls.begin(), controls.end(),
                            [](const auto &control) { return control.music_corner >= 0; }) &&
                cv::norm(cornerSource(document, 1) - placed) < 1e-3,
            "deleting all control points did not keep the rectangle and its placed corner");
}

void checkDiagnosticCropFallback(const Document &music, const fs::path &folder) {
    const auto source = folder / "diagnostic-no-page.png";
    cv::imwrite(source.string(), cv::Mat(sourceSize(music), CV_8UC3, cv::Scalar::all(0)));
    auto document = openDocument(source);
    require(document.analysis_scale == music.analysis_scale, "the black photograph is not alike");
    document.pages = music.pages;
    RenderOptions options;
    options.layer_crops = false;
    options.diagnostic = true;
    for (const char *crop : {"loose", "tight"}) {
        options.crop = crop;
        const auto preview = renderPreview(document, 0, options, {500, 700});
        const auto exported = exportDocument(document, folder / "diagnostic-no-page.tif", options);
        require(preview.canvas.crop_failure_code == "NO_PAGE_AREA" && exported.size() == 1 &&
                    preview.output_size == exported[0].size &&
                    (options.crop == "tight" || exported[0].size == sourceSize(music)),
                "a diagnostic preview of an auto-crop that found no page was not its export");
    }
}

void checkBeyondTheHorizon(const Document &automatic) {
    auto document = automatic;
    const auto bounds = document.pages[0].model.music_bounds;
    const double width = bounds[2] - bounds[0], height = bounds[3] - bounds[1];
    for (const int corner : {0, 1})
        for (const auto &control : document.pages[0].controls)
            if (control.music_corner == corner) {
                moveControlPoint(
                    document, 0, control.id,
                    {corner ? bounds[2] - .12 * width : bounds[0] + .12 * width, bounds[1]});
                break;
            }
    const auto keystone = detail::keystoneHomography(document.pages[0]);
    require(keystone.has_value(), "the music corners drawn in made no keystone");
    const auto &h = *keystone;
    const double horizon = -(h(2, 0) * (bounds[0] + bounds[2]) / 2 + h(2, 2)) / h(2, 1);
    require(std::isfinite(horizon) && horizon > bounds[3], "the keystone has no horizon below");
    setCustomCrop(document, 0,
                  std::array<double, 4>{bounds[0], bounds[1], bounds[2], horizon + .3 * height});
    const auto preview = renderPreview(document, 0, {}, {400, 1600});
    const auto projection = detail::preparedProjection(document, 0);
    int nowhere = 0, shown = 0;
    for (int y = 0; y < preview.bgr.rows; ++y)
        for (int x = 0; x < preview.bgr.cols; ++x)
            if (!detail::finite(projection->forward(
                    preview.canvas.origin +
                    cv::Point2d(x / preview.canvas.ppu, y / preview.canvas.yppu)))) {
                ++nowhere;
                shown += preview.bgr.at<cv::Vec3b>(y, x) != cv::Vec3b::all(255);
            }
    require(nowhere > 1000 && shown == 0,
            "points beyond a keystone's horizon were not white: " + std::to_string(shown) + " of " +
                std::to_string(nowhere));
}

void checkMusicCornerHandles(const Document &automatic, const fs::path &folder) {
    const auto &page = automatic.pages.at(0);
    const auto bounds = page.model.music_bounds;
    const std::array<cv::Point2d, 4> expected = {
        cv::Point2d(bounds[0], bounds[1]), cv::Point2d(bounds[2], bounds[1]),
        cv::Point2d(bounds[2], bounds[3]), cv::Point2d(bounds[0], bounds[3])};
    RenderOptions options;
    options.width = 500;
    const auto original_preview = renderPreview(automatic, 0, options, {500, 700});
    auto no_corners = automatic;
    auto &observations = no_corners.pages[0].controls;
    observations.erase(
        std::remove_if(observations.begin(), observations.end(),
                       [](const auto &control) { return control.music_corner >= 0; }),
        observations.end());
    const auto no_corner_preview = renderPreview(no_corners, 0, options, {500, 700});
    require(original_preview.bgr.size() == no_corner_preview.bgr.size() &&
                cv::norm(original_preview.bgr, no_corner_preview.bgr, cv::NORM_INF) == 0,
            "passive music corners changed the automatic rendering");
    for (int corner = 0; corner < 4; ++corner) {
        const auto handle =
            std::find_if(page.controls.begin(), page.controls.end(),
                         [corner](const auto &control) { return control.music_corner == corner; });
        require(handle != page.controls.end() && handle->anchor == expected[corner] &&
                    handle->position == expected[corner] && !handle->edited,
                "a music rectangle corner handle is missing or misplaced");
        auto edited = automatic;
        const auto target =
            handle->anchor +
            cv::Point2d((corner == 0 || corner == 3 ? -.015 : .015) * (bounds[2] - bounds[0]),
                        (corner < 2 ? -.015 : .015) * (bounds[3] - bounds[1]));
        const auto target_source = pageToSource(automatic, 0, target);
        std::array<cv::Point2d, 4> corner_sources;
        for (int other = 0; other < 4; ++other)
            corner_sources[other] = pageToSource(automatic, 0, expected[other]);
        moveControlPoint(edited, 0, handle->id, target);
        const auto &moved_controls = edited.pages[0].controls;
        const auto moved =
            std::find_if(moved_controls.begin(), moved_controls.end(),
                         [corner](const auto &control) { return control.music_corner == corner; });
        require(musicCornerCorrected(edited, 0, corner) && moved != moved_controls.end() &&
                    !moved->edited && cv::norm(moved->position - expected[corner]) < 1e-9,
                "a corrected music corner's handle did not return to the rectangle's corner");
        require(cv::norm(pageToSource(edited, 0, expected[corner]) - target_source) < 1e-6,
                "correcting a music corner did not bring its content to the rectangle's corner");
        for (int other = 0; other < 4; ++other)
            if (other != corner)
                require(cv::norm(pageToSource(edited, 0, expected[other]) - corner_sources[other]) <
                            1e-6,
                        "correcting one music corner moved another");
        const auto session = folder / ("music-corner-" + std::to_string(corner) + ".dewarper");
        saveSession(session, edited, options);
        const auto restored = loadSession(session);
        require(restored.pages[0].keystone == edited.pages[0].keystone &&
                    cv::norm(pageToSource(restored, 0, expected[corner]) - target_source) < 1e-6,
                "a saved music corner correction did not round-trip");
        resetControlPoint(edited, 0, handle->id);
        require(!musicCornerCorrected(edited, 0, corner) && !edited.pages[0].keystone,
                "resetting a music corner kept its correction");
        const auto reset_preview = renderPreview(edited, 0, options, {500, 700});
        require(reset_preview.bgr.size() == original_preview.bgr.size() &&
                    cv::norm(reset_preview.bgr, original_preview.bgr, cv::NORM_INF) == 0,
                "resetting a music corner did not restore the automatic rendering");
    }
    {
        auto document = automatic;
        const auto &controls = document.pages[0].controls;
        const auto staff = std::find_if(controls.begin(), controls.end(), [](const auto &control) {
            return control.music_corner < 0 && control.guide_id < 0;
        });
        require(staff != controls.end(), "the music page has no staff handle");
        const auto staff_id = staff->id;
        const auto staff_target = staff->anchor + cv::Point2d(.002, -.002);
        moveControlPoint(document, 0, staff_id, staff_target);
        const auto staff_source = pageToSource(document, 0, staff_target);
        const auto corner_handle =
            std::find_if(document.pages[0].controls.begin(), document.pages[0].controls.end(),
                         [](const auto &control) { return control.music_corner == 1; });
        moveControlPoint(document, 0, corner_handle->id,
                         expected[1] + cv::Point2d(.01 * (bounds[2] - bounds[0]), 0));
        const auto after =
            std::find_if(document.pages[0].controls.begin(), document.pages[0].controls.end(),
                         [staff_id](const auto &control) { return control.id == staff_id; });
        require(after->edited && cv::norm(after->position - staff_target) < 1e-12 &&
                    cv::norm(pageToSource(document, 0, staff_target) - staff_source) < 1e-6,
                "a corner correction moved a staff-point correction off its content");
        const auto &corrected = document.pages[0];
        const auto corner_source =
            corrected.model.forward((*corrected.keystone)[1]) / document.analysis_scale;
        resetControlPoints(document, 0);
        require(musicCornerCorrected(document, 0, 1) &&
                    cv::norm(pageToSource(document, 0, expected[1]) - corner_source) < 1e-6,
                "resetting the control points changed the perspective rectangle");
        require(automaticControlPoints(document, 0),
                "reset control points do not count as the automatic ones");
        require(perspectiveRectangleResettable(document, 0),
                "a corrected music rectangle cannot be reset");
        resetPerspectiveRectangle(document, 0);
        require(!document.pages[0].keystone && !musicCornerCorrected(document, 0, 1) &&
                    !perspectiveRectangleResettable(document, 0),
                "resetting the perspective rectangle kept a corner correction");
    }
    {
        auto document = automatic;
        const auto corner =
            std::find_if(document.pages[0].controls.begin(), document.pages[0].controls.end(),
                         [](const auto &control) { return control.music_corner == 0; });
        moveControlPoint(document, 0, corner->id,
                         expected[0] - cv::Point2d(.01 * (bounds[2] - bounds[0]), 0));
        const auto middle = (expected[1] + expected[2]) * .5;
        bendMusicSide(document, 0, 1, middle,
                      middle + cv::Point2d(.01 * (bounds[2] - bounds[0]), 0));
        const auto corrected = document;
        const auto placed = cornerSource(document, 0);
        clearControlPoints(document, 0);
        const auto kept = [&](const Document &cleared) {
            const auto &controls = cleared.pages[0].controls;
            return perspectiveRectangleShown(cleared, 0) && musicCornerCorrected(cleared, 0, 0) &&
                   !controlPointsClearable(cleared, 0) &&
                   std::all_of(controls.begin(), controls.end(),
                               [](const auto &control) {
                                   return control.music_corner >= 0 || control.rectangle_side >= 0;
                               }) &&
                   std::any_of(controls.begin(), controls.end(),
                               [](const auto &control) { return control.rectangle_side == 1; }) &&
                   cv::norm(cornerSource(cleared, 0) - placed) < 1e-3;
        };
        require(kept(document),
                "deleting all control points of a music page took its rectangle or bent side");
        const auto session = folder / "cleared-music-rectangle.dewarper";
        saveSession(session, document, options);
        document = loadSession(session);
        require(kept(document), "a music rectangle kept by deleting all control points changed "
                                "after reopening the session");
        require(musicCornerCorrected(corrected, 0, 0) &&
                    std::any_of(corrected.pages[0].controls.begin(),
                                corrected.pages[0].controls.end(),
                                [](const auto &control) { return control.rectangle_side == 1; }),
                "clearing mutated the saved music rectangle used by undo");
    }
    {
        auto document = automatic;
        std::array<cv::Point2d, 4> photographed;
        for (int corner = 0; corner < 4; ++corner)
            photographed[corner] = cornerSource(document, corner);
        clearControlPoints(document, 0);
        const auto &cleared = document.pages[0];
        const auto rectangle = cleared.model.music_bounds;
        require(cleared.controls.size() == 4 && cleared.keystone &&
                    perspectiveRectangleShown(document, 0) && !controlPointsClearable(document, 0),
                "deleting all control points of a music page took its rectangle or kept others");
        for (int corner = 0; corner < 4; ++corner)
            require(cv::norm(cornerSource(document, corner) - photographed[corner]) < 1e-3,
                    "deleting all control points moved an uncorrected music rectangle");
        require(cleared.automatic_model &&
                    cleared.model.diagnostics.value("mode", "") == "passthrough",
                "clearing a music page kept its automatic correction");
        const auto source = sourceSize(document);
        for (const auto &corner :
             {cv::Point2d(rectangle[0], rectangle[1]), cv::Point2d(rectangle[2], rectangle[3])}) {
            const auto photographed = pageToSource(document, 0, corner);
            require(photographed.x >= 0 && photographed.y >= 0 &&
                        photographed.x <= source.width - 1 && photographed.y <= source.height - 1,
                    "a cleared music rectangle lies outside the photograph");
        }
        const auto corner =
            std::find_if(document.pages[0].controls.begin(), document.pages[0].controls.end(),
                         [](const auto &control) { return control.music_corner == 2; });
        const cv::Point2d target =
            corner->position +
            cv::Point2d(.01 * (rectangle[2] - rectangle[0]), .01 * (rectangle[3] - rectangle[1]));
        const auto target_source = pageToSource(document, 0, target);
        moveControlPoint(document, 0, corner->id, target);
        require(musicCornerCorrected(document, 0, 2) &&
                    cv::norm(pageToSource(document, 0, {rectangle[2], rectangle[3]}) -
                             target_source) < 1e-6,
                "a music corner moved after clearing did not correct the perspective");
        resetControlPoints(document, 0);
        resetPerspectiveRectangle(document, 0);
        const auto reset_preview = renderPreview(document, 0, options, {500, 700});
        require(reset_preview.bgr.size() == original_preview.bgr.size() &&
                    cv::norm(reset_preview.bgr, original_preview.bgr, cv::NORM_INF) == 0,
                "resetting a cleared music page did not restore the automatic rendering");
    }
    {
        auto document = automatic;
        const auto middle = (expected[1] + expected[2]) * .5;
        bendMusicSide(document, 0, 1, middle,
                      middle + cv::Point2d(.01 * (bounds[2] - bounds[0]), 0));
        const auto shape = [](const Document &page) {
            std::vector<cv::Point2d> points;
            for (const auto &control : page.pages[0].controls)
                if (control.music_corner >= 0 || control.rectangle_side >= 0)
                    points.push_back(pageToSource(page, 0, control.position));
            return points;
        };
        const auto before = shape(document);
        clearControlPoints(document, 0);
        const auto after = shape(document);
        const bool kept =
            before.size() > 4 && after.size() == before.size() &&
            std::all_of(before.begin(), before.end(), [&](const cv::Point2d &point) {
                return std::any_of(after.begin(), after.end(), [&](const cv::Point2d &now) {
                    return cv::norm(now - point) < 1e-3;
                });
            });
        require(kept, "deleting all control points moved a music rectangle or its bent side");
    }
    {
        auto document = automatic;
        const auto corner =
            std::find_if(document.pages[0].controls.begin(), document.pages[0].controls.end(),
                         [](const auto &control) { return control.music_corner == 3; });
        moveControlPoint(document, 0, corner->id,
                         expected[3] + cv::Point2d(-.01 * (bounds[2] - bounds[0]),
                                                   .01 * (bounds[3] - bounds[1])));
        bendMusicSide(document, 0, 0, (expected[0] + expected[1]) * .5,
                      (expected[0] + expected[1]) * .5 +
                          cv::Point2d(0, -.01 * (bounds[3] - bounds[1])));
        removePerspectiveRectangle(document, 0);
        require(!perspectiveRectangleShown(document, 0) && !document.pages[0].keystone &&
                    document.pages[0].controls.size() == observations.size(),
                "removing the perspective rectangle left its corners or corrections");
        const auto removed_preview = renderPreview(document, 0, options, {500, 700});
        require(removed_preview.bgr.size() == original_preview.bgr.size() &&
                    cv::norm(removed_preview.bgr, original_preview.bgr, cv::NORM_INF) == 0,
                "removing the perspective rectangle did not restore the automatic rendering");
        const auto session = folder / "music-without-rectangle.dewarper";
        saveSession(session, document, options);
        document = loadSession(session);
        require(!perspectiveRectangleShown(document, 0) &&
                    perspectiveRectangleResettable(document, 0),
                "a removed music rectangle came back in a saved session");
        resetPerspectiveRectangle(document, 0);
        require(perspectiveRectangleShown(document, 0) && !document.pages[0].keystone,
                "resetting a removed music rectangle did not bring it back");
    }
    const auto staff_handle = observations.at(observations.size() / 2);
    moveControlPoint(no_corners, 0, staff_handle.id,
                     staff_handle.anchor + cv::Point2d(.002, -.002));
    const auto legacy_path = folder / "legacy-music-controls.dewarper";
    saveSession(legacy_path, no_corners, options);
    auto legacy = readProjectJson(legacy_path);
    for (auto &control : legacy["pages"][0]["controls"])
        control.erase("music_corner");
    std::ofstream(legacy_path) << legacy.dump(2);
    const auto upgraded = loadSession(legacy_path);
    require(upgraded.pages[0].controls.size() == observations.size() + 4,
            "an older music project did not gain four corner handles");
    const auto legacy_preview = renderPreview(no_corners, 0, options, {500, 700});
    const auto upgraded_preview = renderPreview(upgraded, 0, options, {500, 700});
    require(legacy_preview.bgr.size() == upgraded_preview.bgr.size() &&
                cv::norm(legacy_preview.bgr, upgraded_preview.bgr, cv::NORM_INF) == 0,
            "adding corner handles changed a saved staff-point correction");
}

void checkCropBackgrounds(const fs::path &folder) {
    cv::Mat image(1000, 760, CV_8UC3, cv::Scalar(40, 45, 50));
    const cv::Scalar paper(200, 220, 235);
    cv::rectangle(image, {80, 60}, {680, 940}, paper, cv::FILLED);
    for (int row = 0; row < 16; ++row)
        cv::putText(image, "BACKGROUND TEXT " + std::to_string(row), {130, 130 + row * 50},
                    cv::FONT_HERSHEY_SIMPLEX, .8, cv::Scalar::all(25), 2, cv::LINE_AA);
    const auto source = folder / "crop-background.tif";
    writeTiff(source, image, {});
    AnalysisOptions analysis;
    analysis.page_count = 1;
    analysis.music = false;
    analysis.crinkled = false;
    const auto document = openDocument(source, analysis);
    RenderOptions render;
    render.crop = "loose";
    render.extra_crop_margin = 17;
    render.layer_crops = false;
    require(render.crop_background == "photographed",
            "crops do not show the photograph by default");
    const auto read = [&](const std::string &background, bool layers = false) {
        auto options = render;
        options.crop_background = background;
        options.layer_crops = layers;
        const auto output =
            folder /
            ("crop-background-" +
             std::to_string(std::hash<std::string>{}(background + (layers ? "L" : ""))) + ".tif");
        exportDocument(document, output, options);
        return std::make_pair(output, cv::imread(output.string(), cv::IMREAD_UNCHANGED));
    };
    const auto near = [](const cv::Vec3b &a, const cv::Scalar &b, double tolerance) {
        return std::abs(a[0] - b[0]) <= tolerance && std::abs(a[1] - b[1]) <= tolerance &&
               std::abs(a[2] - b[2]) <= tolerance;
    };
    for (const bool layers : {false, true}) {
        const auto [path, transparent] = read("transparent", layers);
        require(transparent.type() == CV_8UC4, "a transparent crop has no alpha channel");
        {
            std::unique_ptr<TIFF, decltype(&TIFFClose)> tiff(TIFFOpen(path.string().c_str(), "r"),
                                                             TIFFClose);
            uint16_t count = 0, *kinds = nullptr;
            require(tiff && TIFFGetField(tiff.get(), TIFFTAG_EXTRASAMPLES, &count, &kinds) &&
                        count == 1 && kinds[0] == EXTRASAMPLE_UNASSALPHA,
                    "a transparent crop's alpha is not an unassociated alpha channel");
        }
        const auto corner = transparent.at<cv::Vec4b>(2, 2);
        const auto middle = transparent.at<cv::Vec4b>(transparent.rows / 2, transparent.cols / 2);
        require(corner[3] == 0 && middle[3] == 255,
                layers ? "a layer crop's table is not transparent around an opaque page"
                       : "a crop's table is not transparent around an opaque page");
    }
    {
        cv::Mat filled(1000, 760, CV_16SC3, paper), grain(filled.size(), CV_16SC3);
        cv::RNG random(5);
        random.fill(grain, cv::RNG::NORMAL, cv::Scalar::all(0), cv::Scalar::all(2.));
        filled += grain;
        filled.convertTo(filled, CV_8UC3);
        for (int row = 0; row < 18; ++row)
            cv::putText(filled, "FILLED PAGE TEXT " + std::to_string(row), {20, 40 + row * 55},
                        cv::FONT_HERSHEY_SIMPLEX, .8, cv::Scalar::all(25), 2, cv::LINE_AA);
        const auto filled_source = folder / "crop-background-filled.tif";
        writeTiff(filled_source, filled, {});
        auto options = render;
        options.crop = "tight";
        options.extra_crop_margin = 0;
        options.layer_crops = true;
        options.crop_background = "transparent";
        const auto filled_document = openDocument(filled_source, analysis);
        const auto output = folder / "crop-background-filled-output.tif";
        exportDocument(filled_document, output, options);
        const auto cropped = cv::imread(output.string(), cv::IMREAD_UNCHANGED);
        options.crop.clear();
        const auto whole = planCanvas(filled_document, 0, options).size;
        require(!cropped.empty() && cropped.cols >= .98 * whole.width &&
                    cropped.rows >= .98 * whole.height,
                "a layer crop cut into a page filling the photograph");
        cv::Mat alpha;
        if (cropped.channels() == 4)
            cv::extractChannel(cropped, alpha, 3);
        require(alpha.empty() || cv::countNonZero(alpha == 255) >= .99 * alpha.total(),
                "a layer crop made part of a page filling the photograph transparent");
    }
    const auto check_fill = [&](const std::string &background, const cv::Scalar &colour,
                                double tolerance, const char *message) {
        const auto pixels = read(background).second;
        require(pixels.type() == CV_8UC3 && near(pixels.at<cv::Vec3b>(2, 2), colour, tolerance) &&
                    near(pixels.at<cv::Vec3b>(pixels.rows - 3, pixels.cols - 3), colour, tolerance),
                message);
    };
    check_fill("paper", paper, 8, "a paper-coloured crop background is not the paper's colour");
    check_fill("white", cv::Scalar::all(255), 0, "a white crop background is not white");
    check_fill("#102030", cv::Scalar(48, 32, 16), 0, "a custom crop background colour is wrong");
    check_fill("photographed", cv::Scalar(40, 45, 50), 6, "a photographed crop lost its table");
    auto transparent = render;
    transparent.crop_background = "transparent";
    const auto preview = renderPreview(document, 0, transparent, {380, 500});
    require(preview.alpha.size() == preview.bgr.size() && preview.alpha.at<uchar>(1, 1) == 0 &&
                preview.alpha.at<uchar>(preview.alpha.rows / 2, preview.alpha.cols / 2) == 255,
            "a transparent crop's preview has no alpha");
    auto photographed = render;
    photographed.crop_background = "photographed";
    require(renderPreview(document, 0, photographed, {380, 500}).alpha.empty(),
            "a photographed crop's preview has an alpha channel");
    const auto loose = planCanvas(document, 0, render);
    auto custom = document;
    setCustomCrop(custom, 0,
                  std::array<double, 4>{loose.origin.x, loose.origin.y,
                                        loose.origin.x + (loose.size.width - 1) / loose.ppu,
                                        loose.origin.y + (loose.size.height - 1) / loose.yppu});
    auto custom_render = render;
    custom_render.crop.clear();
    custom_render.extra_crop_margin = 0;
    custom_render.crop_background = "transparent";
    for (const bool layers : {false, true}) {
        auto options = custom_render;
        options.layer_crops = layers;
        const auto canvas = planCanvas(custom, 0, options);
        require(!canvas.page_mask.empty() && canvas.warnings.empty() &&
                    canvas.crop.value("page_mask", "") == "paper outline",
                layers ? "a custom crop has no page for its margin with layer crops"
                       : "a custom crop has no page for its margin");
        const auto output = folder / (layers ? "custom-crop-layers.tif" : "custom-crop.tif");
        exportDocument(custom, output, options);
        const auto pixels = cv::imread(output.string(), cv::IMREAD_UNCHANGED);
        require(pixels.type() == CV_8UC3 &&
                    near(pixels.at<cv::Vec3b>(2, 2), cv::Scalar(40, 45, 50), 6),
                "a custom crop is not shown whole, its table as photographed");
        auto framed_options = options;
        framed_options.extra_crop_margin = 12;
        const auto framed_output =
            folder / (layers ? "custom-margin-layers.tif" : "custom-margin.tif");
        exportDocument(custom, framed_output, framed_options);
        const auto framed = cv::imread(framed_output.string(), cv::IMREAD_UNCHANGED);
        require(framed.type() == CV_8UC4 && framed.at<cv::Vec4b>(1, 1)[3] == 0 &&
                    framed.at<cv::Vec4b>(12 + 2, 12 + 2)[3] == 255 &&
                    framed.at<cv::Vec4b>(framed.rows / 2, framed.cols / 2)[3] == 255,
                "a custom crop's margin does not set its page apart around a whole box");
    }
    {
        auto options = custom_render;
        options.crop_background = "photographed";
        const auto output = folder / "custom-crop-photographed.tif";
        exportDocument(custom, output, options);
        const auto pixels = cv::imread(output.string(), cv::IMREAD_UNCHANGED);
        require(pixels.type() == CV_8UC3 &&
                    near(pixels.at<cv::Vec3b>(2, 2), cv::Scalar(40, 45, 50), 6) &&
                    planCanvas(custom, 0, options).page_mask.empty(),
                "a photographed custom crop lost its table");
        const auto preview = renderPreview(custom, 0, custom_render, {380, 500});
        require(preview.alpha.empty(),
                "a transparent custom crop without a margin, shown whole, has an alpha channel");
    }
    {
        const auto dark_source = folder / "custom-crop-no-page.tif";
        writeTiff(dark_source, cv::Mat(120, 160, CV_8UC3, cv::Scalar::all(0)), {});
        auto no_page = openDocument(dark_source, analysis);
        auto tight = custom_render;
        tight.crop = "tight";
        require(planCanvas(no_page, 0, tight).crop_failure_code == "NO_PAGE_AREA",
                "the photograph without a page has a page");
        const auto whole = planCanvas(no_page, 0, custom_render);
        setCustomCrop(
            no_page, 0,
            std::array<double, 4>{whole.origin.x + 10 / whole.ppu, whole.origin.y + 10 / whole.yppu,
                                  whole.origin.x + (whole.size.width - 11) / whole.ppu,
                                  whole.origin.y + (whole.size.height - 11) / whole.yppu});
        const auto canvas = planCanvas(no_page, 0, custom_render);
        const auto preview = renderPreview(no_page, 0, custom_render, {380, 500});
        require(canvas.page_mask.empty() && canvas.warnings.empty() &&
                    canvas.crop_failure_code.empty() && preview.alpha.empty() &&
                    preview.warnings.empty(),
                "a custom crop without a page was not kept whole, or warned");
    }
    {
        cv::Mat single(1600, 1150, CV_8UC3, cv::Scalar(60, 70, 85));
        single(cv::Rect(40, 60, 150, 1480)).setTo(cv::Scalar(185, 200, 214));
        single(cv::Rect(190, 100, 900, 1400)).setTo(cv::Scalar(212, 225, 234));
        for (int y = 220; y < 1420; y += 46)
            for (int x = 290; x + 150 < 1010; x += 170)
                cv::putText(single, "fold page", {x, y}, cv::FONT_HERSHEY_SIMPLEX, .8,
                            cv::Scalar::all(35), 2, cv::LINE_AA);
        for (int y = 60; y < 1540; ++y)
            for (int dx = -2; dx <= 2; ++dx) {
                auto &pixel = single.at<cv::Vec3b>(y, 190 + dx);
                for (int c = 0; c < 3; ++c)
                    pixel[c] = cv::saturate_cast<std::uint8_t>(
                        pixel[c] * (1. - .09 * (1. - std::abs(dx) / 3.)));
            }
        const auto seam_source = folder / "custom-crop-folds.tif";
        writeTiff(seam_source, single, {});
        auto seam = openDocument(seam_source, analysis);
        auto tight = custom_render;
        tight.crop = "tight";
        const auto automatic = planCanvas(seam, 0, tight);
        require(!automatic.page_mask.empty() &&
                    automatic.crop.at("detection").value("clipped_at_folds", 0) > 0,
                "the seam did not bound the automatic crop's page");
        const auto whole = planCanvas(seam, 0, custom_render);
        setCustomCrop(seam, 0,
                      std::array<double, 4>{whole.origin.x, whole.origin.y,
                                            whole.origin.x + (whole.size.width - 1) / whole.ppu,
                                            whole.origin.y + (whole.size.height - 1) / whole.yppu});
        const auto custom_canvas = planCanvas(seam, 0, custom_render);
        const cv::Rect strip(60, 300, 110, 1000), page_part(400, 400, 500, 800);
        require(!custom_canvas.page_mask.empty() &&
                    custom_canvas.page_mask.size() == automatic.page_mask.size(),
                "a custom crop beside a seam has no page");
        require(cv::countNonZero(custom_canvas.page_mask(page_part)) == page_part.area() &&
                    cv::countNonZero(automatic.page_mask(strip)) < .02 * strip.area() &&
                    cv::countNonZero(custom_canvas.page_mask(strip)) > .98 * strip.area(),
                "a custom crop's page followed a fold");
    }
    auto uncropped = render;
    uncropped.crop.clear();
    require(renderPreview(document, 0, uncropped, {380, 500}).alpha.empty(),
            "an uncropped preview has an alpha channel");
    for (const auto *invalid : {"#12345", "#GG0000", "blue", "", "Transparent"}) {
        auto options = render;
        options.crop_background = invalid;
        bool refused = false;
        try {
            planCanvas(document, 0, options);
        } catch (const std::invalid_argument &) {
            refused = true;
        }
        require(refused && !validCropBackground(invalid),
                "an invalid crop background was accepted");
    }
    auto chosen = render;
    chosen.crop_background = "#102030";
    const auto session = folder / "crop-background.dewarp";
    saveSession(session, document, chosen);
    RenderOptions restored;
    loadSession(session, &restored);
    require(restored.crop_background == "#102030", "a session lost its crop background");
    auto data = readProjectJson(session);
    std::function<void(json &)> forget = [&](json &value) {
        if (value.is_object()) {
            value.erase("crop_background");
            for (auto &item : value)
                forget(item);
        } else if (value.is_array())
            for (auto &item : value)
                forget(item);
    };
    forget(data);
    std::ofstream(session) << data.dump();
    loadSession(session, &restored);
    require(restored.crop_background == "photographed",
            "a session from before crop backgrounds did not take the default background");
    SettingDefaults defaults;
    defaults.rendering.crop_background = "paper";
    loadSession(session, &restored, {}, defaults);
    require(restored.crop_background == "paper",
            "a session from before crop backgrounds did not take the caller's default");
}

void checkContentBoxCrops(const fs::path &folder) {
    const cv::Scalar table(40, 45, 50), paper(200, 220, 235);
    cv::Mat image(1000, 760, CV_8UC3, table);
    const std::vector<cv::Point> sheet{{80, 60}, {500, 60}, {680, 240}, {680, 940}, {80, 940}};
    cv::fillPoly(image, std::vector<std::vector<cv::Point>>{sheet}, paper);
    cv::putText(image, "CONTENT BOX TITLE", {130, 110}, cv::FONT_HERSHEY_SIMPLEX, .8,
                cv::Scalar::all(25), 2, cv::LINE_AA);
    for (int row = 0; row < 12; ++row) {
        cv::putText(image, "CONTENT BOX ROW " + std::to_string(row), {130, 300 + row * 50},
                    cv::FONT_HERSHEY_SIMPLEX, .8, cv::Scalar::all(25), 2, cv::LINE_AA);
        cv::putText(image, "END", {580, 300 + row * 50}, cv::FONT_HERSHEY_SIMPLEX, .8,
                    cv::Scalar::all(25), 2, cv::LINE_AA);
    }
    const auto source = folder / "content-box.tif";
    writeTiff(source, image, {});
    AnalysisOptions analysis;
    analysis.page_count = 1;
    analysis.music = false;
    analysis.crinkled = false;
    const auto same = [](const cv::Mat &a, const cv::Mat &b) {
        return a.size() == b.size() && a.type() == b.type() && cv::norm(a, b, cv::NORM_INF) == 0;
    };
    const auto differing = [](const cv::Mat &a, const cv::Mat &b) {
        cv::Mat differs;
        cv::compare(a, b, differs, cv::CMP_NE);
        cv::cvtColor(differs, differs, cv::COLOR_BGR2GRAY);
        return differs;
    };
    for (const bool layers : {false, true}) {
        const auto document = openDocument(source, analysis);
        if (layers) {
            auto measured = measureLayers(document, 0);
            const double scale = document.analysis_scale;
            cv::circle(measured.labels, {cvRound(350 * scale), cvRound(200 * scale)},
                       cvRound(20 * scale), static_cast<int>(Layer::Background), cv::FILLED);
            cv::circle(measured.labels, {cvRound(620 * scale), cvRound(120 * scale)},
                       cvRound(15 * scale), static_cast<int>(Layer::Page), cv::FILLED);
            detail::preparedPage(*document.render_cache, document, 0)->layers =
                std::make_shared<const LayerMeasurements>(std::move(measured));
        }
        const std::string label = layers ? "a layer " : "a ";
        RenderOptions box;
        box.crop = "content";
        box.layer_crops = layers;
        auto layer = box;
        layer.crop = "content-layer";
        const auto box_canvas = planCanvas(document, 0, box),
                   layer_canvas = planCanvas(document, 0, layer);
        require(box_canvas.size == layer_canvas.size && box_canvas.origin == layer_canvas.origin &&
                    !box_canvas.crop.value("blank", true) &&
                    box_canvas.crop.value("mode", "") == "content" &&
                    layer_canvas.crop.value("mode", "") == "content-layer" &&
                    !layer_canvas.page_mask.empty(),
                label + "content box and content layer are not the same rectangle");
        const double scale = document.analysis_scale;
        require(!layers || (layer_canvas.crop.value("page_mask", "") ==
                                "layers within the paper outline" &&
                            layer_canvas.page_mask.at<std::uint8_t>(cvRound(120 * scale),
                                                                    cvRound(620 * scale)) == 0),
                "a layer content layer's page reaches beyond the paper outline");
        const auto exported = [&](RenderOptions options, const std::string &background,
                                  int margin = 0) {
            options.crop_background = background;
            options.extra_crop_margin = margin;
            const auto output = folder / ("content-" + std::to_string(layers) + "-" +
                                          std::to_string(std::hash<std::string>{}(
                                              options.crop + background + std::to_string(margin))) +
                                          ".tif");
            exportDocument(document, output, options);
            return cv::imread(output.string(), cv::IMREAD_UNCHANGED);
        };
        const auto photographed = exported(box, "photographed");
        for (const auto *background : {"white", "transparent", "paper", "#102030"})
            require(same(exported(box, background), photographed),
                    label + "content box showed its " + background + " background");
        auto shown = box;
        shown.crop_background = "white";
        const auto preview = renderPreview(document, 0, shown, {380, 500});
        shown.crop_background = "photographed";
        require(preview.alpha.empty() &&
                    same(preview.bgr, renderPreview(document, 0, shown, {380, 500}).bgr),
                label + "content box's preview showed its background");
        std::vector<cv::Mat> clear;
        cv::split(exported(layer, "transparent"), clear);
        require(clear.size() == 4, label + "transparent content layer has no alpha channel");
        cv::Mat beyond = clear[3] == 0, on_page = clear[3] == 255, colours;
        cv::merge(std::vector<cv::Mat>(clear.begin(), clear.begin() + 3), colours);
        require(cv::countNonZero(on_page & differing(colours, photographed)) == 0 &&
                    cv::countNonZero(beyond) > 500,
                label + "content layer did not set its page apart: " +
                    std::to_string(cv::countNonZero(beyond)));
        const auto white = exported(layer, "white");
        const cv::Mat blank(white.size(), white.type(), cv::Scalar::all(255));
        const int trim = static_cast<int>(std::ceil(4. / scale)) + 2;
        cv::Mat within;
        cv::erode(on_page, within, cv::Mat::ones(2 * trim + 1, 2 * trim + 1, CV_8U), {-1, -1}, 1,
                  cv::BORDER_CONSTANT, cv::Scalar(0));
        const cv::Mat within_differing = within & differing(white, photographed);
        const int beyond_not_white = cv::countNonZero(beyond & differing(white, blank)),
                  within_not_photograph = cv::countNonZero(within_differing),
                  ring_white = cv::countNonZero(on_page & ~within & ~differing(white, blank));
        const auto where = cv::boundingRect(within_differing);
        require(beyond_not_white == 0 && within_not_photograph == 0 && ring_white > 0,
                label + "white content layer was not white beyond its page alone: " +
                    std::to_string(beyond_not_white) + " beyond not white, " +
                    std::to_string(within_not_photograph) + " within not the photograph at " +
                    std::to_string(where.x) + "," + std::to_string(where.y) + " " +
                    std::to_string(where.width) + "x" + std::to_string(where.height) + " of " +
                    std::to_string(white.cols) + "x" + std::to_string(white.rows) + ", " +
                    std::to_string(ring_white) + " of the page's edge white");
        const auto framed = exported(box, "transparent", 17);
        const cv::Rect inner(17, 17, photographed.cols, photographed.rows);
        cv::Mat outer(framed.size(), CV_8U, cv::Scalar(255));
        outer(inner).setTo(0);
        std::vector<cv::Mat> parts;
        cv::split(framed, parts);
        require(parts.size() == 4 && cv::countNonZero(parts[3] & outer) == 0 &&
                    cv::countNonZero(parts[3](inner) != 255) == 0,
                label + "content box's margin alone is not transparent");
        cv::merge(std::vector<cv::Mat>(parts.begin(), parts.begin() + 3), colours);
        require(same(colours(inner), photographed), label + "content box's margin changed the box");
        const auto box_paper = exported(box, "paper", 17),
                   layer_paper = exported(layer, "paper", 17);
        require(cv::countNonZero(differing(box_paper, layer_paper) & outer) == 0 &&
                    same(box_paper(inner), photographed),
                label + "content box's paper margin is not the content layer's");
    }
}

bool sameHandles(const std::vector<ControlPoint> &a, const std::vector<ControlPoint> &b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                      [](const ControlPoint &x, const ControlPoint &y) {
                          return x.id == y.id && x.anchor == y.anchor && x.position == y.position &&
                                 x.edited == y.edited && x.music_corner == y.music_corner &&
                                 x.guide_id == y.guide_id && x.guide_axis == y.guide_axis &&
                                 x.rectangle_side == y.rectangle_side && x.marker == y.marker &&
                                 x.local == y.local;
                      });
}

void checkLightProjects(const fs::path &work, const fs::path &folder) {
    AnalysisOptions music;
    music.music = true;
    music.crinkled = false;
    auto text = music;
    text.music = false;
    auto facing = music;
    facing.page_count = 2;
    BatchProject project;
    for (const auto &[source, options] : std::vector<std::pair<fs::path, AnalysisOptions>>{
             {work / "synthetic/convex_indented/input.tif", music},
             {work / "synthetic/flat_perspective/input.tif", text},
             {work / "facing/both_full/input.tif", facing}})
        project.images.emplace_back(std::make_shared<Document>(openDocument(source, options)));
    auto &moved = *project.images[1].document;
    require(moved.pages.size() == 1 && moved.pages[0].controls.size() > 10,
            "the light project's text page has too few handles");
    const auto handle = moved.pages[0].controls[moved.pages[0].controls.size() / 2];
    moveControlPoint(moved, 0, handle.id, handle.position + cv::Point2d(.003, -.002));
    auto &guided = *project.images[2].document;
    require(guided.pages.size() == 2, "the light project's spread has no two pages");
    const auto size = sourceSize(guided);
    addGuide(guided, 0, sourceToPage(guided, 0, {size.width * .25, size.height * .3}),
             sourceToPage(guided, 0, {size.width * .25, size.height * .7}), 0, true);
    project.images[0].renderOptions(0).crop = "tight";
    const auto path = folder / "light.dewarper";
    saveProject(path, project);
    const auto saved = readProjectJson(path);
    const auto light = [&](std::size_t image, std::size_t page) {
        const auto &entry = saved.at("images").at(image).at("document").at("pages").at(page);
        return entry.value("automatic_controls", false) && !entry.contains("controls");
    };
    require(light(0, 0) && !light(1, 0) && !light(2, 0) && light(2, 1),
            "a project kept the automatic handles, or left out edited ones");
    const auto same_projects = [](const Project &a, const Project &b, const std::string &what) {
        require(a.images.size() == b.images.size(), what + ": images lost");
        for (std::size_t i = 0; i < a.images.size(); ++i) {
            const auto &x = *a.images[i].document, &y = *b.images[i].document;
            require(x.pages.size() == y.pages.size(), what + ": pages lost");
            for (std::size_t page = 0; page < x.pages.size(); ++page) {
                require(sameHandles(x.pages[page].controls, y.pages[page].controls) &&
                            x.pages[page].keystone == y.pages[page].keystone &&
                            x.pages[page].placed_corners == y.pages[page].placed_corners,
                        what + ": a page's handles changed");
                const auto options = a.images[i].renderOptions(page);
                const auto before = renderPreview(x, page, options, {500, 700});
                const auto after = renderPreview(y, page, options, {500, 700});
                require(before.bgr.size() == after.bgr.size() &&
                            cv::norm(before.bgr, after.bgr, cv::NORM_INF) == 0 &&
                            before.alpha.size() == after.alpha.size() &&
                            (before.alpha.empty() ||
                             cv::norm(before.alpha, after.alpha, cv::NORM_INF) == 0),
                        what + ": a page's preview changed");
            }
        }
    };
    const auto reopened = loadProject(path);
    same_projects(project, reopened, "a light project");
    const auto again = folder / "light-again.dewarper";
    saveProject(again, reopened);
    require(readProjectText(path, std::string::npos) == readProjectText(again, std::string::npos),
            "a light project saved again changed");
    const auto session = folder / "light-session.dewarper";
    saveSession(session, *project.images[0].document);
    require(sameHandles(loadSession(session).pages[0].controls,
                        project.images[0].document->pages[0].controls),
            "a light session's handles changed");
    auto full = saved;
    for (std::size_t i = 0; i < project.images.size(); ++i)
        for (std::size_t page = 0; page < project.images[i].document->pages.size(); ++page) {
            auto &entry = full["images"][i]["document"]["pages"][page];
            if (!entry.contains("automatic_controls"))
                continue;
            entry.erase("automatic_controls");
            entry["controls"] = json::array();
            for (const auto &control : project.images[i].document->pages[page].controls)
                entry["controls"].push_back({{"id", control.id},
                                             {"anchor", {control.anchor.x, control.anchor.y}},
                                             {"position", {control.position.x, control.position.y}},
                                             {"edited", control.edited},
                                             {"music_corner", control.music_corner},
                                             {"guide_id", control.guide_id},
                                             {"guide_axis", control.guide_axis},
                                             {"rectangle_side", control.rectangle_side}});
        }
    const auto heavy = folder / "every-handle.dewarper";
    writeProjectJson(heavy, full);
    const auto heavy_opened = loadProject(heavy);
    same_projects(project, heavy_opened, "a project with every handle");
    const auto lightened = folder / "lightened.dewarper";
    saveProject(lightened, heavy_opened);
    require(readProjectText(lightened, std::string::npos) ==
                readProjectText(path, std::string::npos),
            "a project with every handle was not light once saved");
    auto neither = saved;
    neither["images"][0]["document"]["pages"][0].erase("automatic_controls");
    const auto broken = folder / "no-handles.dewarper";
    writeProjectJson(broken, neither);
    const auto refused = loadProject(broken);
    require(refused.images.size() == 2 && refused.load_warnings.size() == 1,
            "a page saved without its handles was opened");
}

void checkCustomCropSize(const fs::path &folder) {
    cv::Mat image(900, 700, CV_8UC3, cv::Scalar(60, 70, 80));
    cv::rectangle(image, {70, 50}, {630, 850}, cv::Scalar(210, 225, 235), cv::FILLED);
    for (int row = 0; row < 14; ++row)
        cv::putText(image, "CUSTOM CROP SIZE " + std::to_string(row), {110, 120 + row * 50},
                    cv::FONT_HERSHEY_SIMPLEX, .7, cv::Scalar::all(30), 2, cv::LINE_AA);
    const auto source = folder / "custom-crop-size.tif";
    writeTiff(source, image, {});
    AnalysisOptions analysis;
    analysis.page_count = 1;
    analysis.music = false;
    analysis.crinkled = false;
    const auto document = openDocument(source, analysis);
    const auto base = planCanvas(document, 0, {});
    const cv::Point2d origin = base.origin,
                      span((base.size.width - 1) / base.ppu, (base.size.height - 1) / base.yppu);
    const std::vector<std::array<double, 4>> rectangles{
        {origin.x + .1 * span.x, origin.y + .2 * span.y, origin.x + .8 * span.x,
         origin.y + .9 * span.y},
        {origin.x, origin.y, origin.x + span.x, origin.y + span.y},
        {origin.x + .333 * span.x, origin.y + .05 * span.y, origin.x + .334 * span.x,
         origin.y + .06 * span.y}};
    for (const auto &rectangle : rectangles)
        for (const double scale : {1., .37, 2.5})
            for (const double height : {1., 1.4})
                for (const std::optional<int> width :
                     {std::optional<int>(), std::optional<int>(333)})
                    for (const int margin : {0, 7, -3, -100000})
                        for (const int turns : {0, 1, 2, 3}) {
                            RenderOptions options;
                            options.scale = scale;
                            options.height = height;
                            options.width = width;
                            options.extra_crop_margin = margin;
                            options.quarter_turns = turns;
                            options.crop_background = "photographed";
                            auto cropped = document;
                            setCustomCrop(cropped, 0, rectangle);
                            const auto planned = planCanvas(cropped, 0, options).size;
                            const auto found = customCropSize(planCanvas(document, 0, options),
                                                              rectangle, options);
                            require(found == planned,
                                    "a custom crop's size differs from its plan: " +
                                        std::to_string(found.width) + "x" +
                                        std::to_string(found.height) + " for " +
                                        std::to_string(planned.width) + "x" +
                                        std::to_string(planned.height));
                        }
    const auto uncropped = planCanvas(document, 0, {});
    int short_spans = 0;
    for (int pixels = 1; pixels <= 600; ++pixels) {
        const double left = uncropped.origin.x + (pixels * 37 % 97) / uncropped.ppu,
                     top = uncropped.origin.y + (pixels * 53 % 89) / uncropped.yppu;
        const std::array<double, 4> rectangle{left, top, left + (pixels - 1) / uncropped.ppu,
                                              top + (pixels - 1) / uncropped.yppu};
        const auto size = customCropSize(uncropped, rectangle, {});
        short_spans += size != cv::Size(pixels, pixels);
    }
    require(short_spans == 0,
            "a whole-pixel custom crop lost pixels " + std::to_string(short_spans) + " times");
    RenderOptions tight;
    tight.crop = "tight";
    tight.extra_crop_margin = 5;
    tight.crop_background = "photographed";
    const auto automatic = planCanvas(document, 0, tight);
    require(!automatic.crop.is_null(), "the page was not cropped");
    const double mx = tight.extra_crop_margin / automatic.ppu,
                 my = tight.extra_crop_margin / automatic.yppu;
    auto adjusted = document;
    setCustomCrop(adjusted, 0,
                  std::array<double, 4>{
                      automatic.origin.x + mx, automatic.origin.y + my,
                      automatic.origin.x + (automatic.size.width - 1) / automatic.ppu - mx,
                      automatic.origin.y + (automatic.size.height - 1) / automatic.yppu - my});
    auto custom = tight;
    custom.crop.clear();
    const auto same = planCanvas(adjusted, 0, custom);
    require(same.size == automatic.size && cv::norm(same.origin - automatic.origin) < 1e-9,
            "an automatic crop's pixels as a custom crop made another image");
}

void checkPassthroughCustomCrop(const fs::path &folder) {
    const auto source = folder / "passthrough-custom-crop.png";
    cv::imwrite(source.string(), cv::Mat(301, 401, CV_8UC3, cv::Scalar::all(255)));
    const auto document = openDocument(source);
    require(document.pages[0].model.diagnostics.value("mode", "") == "passthrough",
            "the blank photograph was not passed through");
    const auto page = pageCanvas(document, 0);
    for (const double scale : {.75, 1., 1.3})
        for (const double height : {1., 1.2}) {
            RenderOptions options;
            options.scale = scale;
            options.height = height;
            const auto whole = planCanvas(document, 0, options);
            const std::array<double, 4> box{whole.origin.x, whole.origin.y,
                                            whole.origin.x + (whole.size.width - 1) / whole.ppu,
                                            whole.origin.y + (whole.size.height - 1) / whole.yppu};
            auto cropped = document;
            setCustomCrop(cropped, 0, box);
            const auto custom = planCanvas(cropped, 0, options);
            require(customCropSize(whole, box, options) == whole.size && custom.size == whole.size,
                    "a pass-through page's whole-page custom crop is " +
                        std::to_string(custom.size.width) + "x" +
                        std::to_string(custom.size.height) + ", not " +
                        std::to_string(whole.size.width) + "x" + std::to_string(whole.size.height));
            require(custom.origin == whole.origin && custom.ppu == whole.ppu &&
                        custom.yppu == whole.yppu,
                    "a pass-through page's whole-page custom crop left its pixel grid");
            const auto typed = pageCanvas(cropped, 0);
            require(typed.size == page.size && typed.origin == page.origin &&
                        typed.ppu == page.ppu && typed.yppu == page.yppu,
                    "a pass-through page's pixels moved once its custom crop was its crop");
        }
}

void checkExportResolution(const fs::path &folder) {
    ImageMetadata tags;
    tags.x_dpi = 300;
    tags.y_dpi = 200;
    const auto exported = [&](const Document &document, const std::string &name,
                              const RenderOptions &options) {
        const auto path = folder / ("resolution-" + name + ".tif");
        fs::remove(path);
        exportDocument(document, path, options);
        const auto read = readImage(path, 0, 0);
        return std::pair{cv::Vec2d(read.metadata.x_dpi, read.metadata.y_dpi), read.bgr.size()};
    };
    const auto near = [](cv::Vec2d found, cv::Vec2d expected) {
        return cv::norm(found - expected) <= 1e-4 * cv::norm(expected);
    };
    AnalysisOptions analysis;
    analysis.music = false;
    analysis.crinkled = false;
    analysis.orientation = 0;
    cv::Mat image(1000, 700, CV_8UC3, cv::Scalar::all(242));
    cv::rectangle(image, {65, 65}, {635, 935}, cv::Scalar::all(30), 2);
    for (int row = 0; row < 9; ++row)
        cv::putText(image, "RESOLUTION " + std::to_string(row), {115, 150 + row * 80},
                    cv::FONT_HERSHEY_SIMPLEX, .7, cv::Scalar::all(25), 2, cv::LINE_AA);
    writeTiff(folder / "resolution-page.tif", image, tags);
    const auto page = openDocument(folder / "resolution-page.tif", analysis);
    require(page.pages.size() == 1 &&
                page.pages[0].model.diagnostics.value("mode", "") != "passthrough",
            "the resolution check's page was not corrected");
    RenderOptions options;
    const auto [at_1x, size_1x] = exported(page, "1x", options);
    require(at_1x == cv::Vec2d(300, 200), "a 1x export changed the photograph's resolution");
    options.scale = 2;
    require(exported(page, "scale-2", options).first == cv::Vec2d(600, 400),
            "a Scale 2 export of a 300 x 200 dpi page is not 600 x 400 dpi");
    options.quarter_turns = 1;
    require(exported(page, "scale-2-turned", options).first == cv::Vec2d(400, 600),
            "a turned export's resolution was not turned with it");
    options = {};
    options.height = 1.5;
    require(exported(page, "height", options).first == cv::Vec2d(300, 200),
            "a Height ratio changed the export's resolution");
    options = {};
    options.width = 500;
    const auto canvas = planCanvas(page, 0, options);
    const double magnification = canvas.ppu / canvas.conservative_ppu;
    const auto [at_width, size_width] = exported(page, "width", options);
    require(magnification < .9 && near(at_width, cv::Vec2d(300, 200) * magnification) &&
                std::abs(size_width.width / at_width[0] / (size_1x.width / 300.) - 1) < .02,
            "a Width 500 export's resolution does not keep the page's size");
    writeTiff(folder / "resolution-blank.tif", cv::Mat(301, 401, CV_8UC3, cv::Scalar::all(255)),
              tags);
    auto blank = openDocument(folder / "resolution-blank.tif", analysis);
    require(blank.pages[0].model.diagnostics.value("mode", "") == "passthrough",
            "the resolution check's blank page was not passed through");
    options = {};
    require(exported(blank, "blank-1x", options).first == cv::Vec2d(300, 200),
            "a 1x pass-through changed the photograph's resolution");
    options.scale = 2;
    require(exported(blank, "blank-scale-2", options).first == cv::Vec2d(600, 400),
            "a Scale 2 pass-through of a 300 x 200 dpi page is not 600 x 400 dpi");
    options = {};
    options.width = 500;
    require(near(exported(blank, "blank-width", options).first, cv::Vec2d(300, 200) * 500 / 401.),
            "a Width 500 pass-through's resolution does not keep the page's size");
    options = {};
    options.scale = 2;
    const auto whole = planCanvas(blank, 0, options);
    const cv::Point2d span((whole.size.width - 1) / whole.ppu,
                           (whole.size.height - 1) / whole.yppu);
    setCustomCrop(blank, 0,
                  std::array<double, 4>{whole.origin.x + .1 * span.x, whole.origin.y + .1 * span.y,
                                        whole.origin.x + .9 * span.x,
                                        whole.origin.y + .9 * span.y});
    require(exported(blank, "blank-cropped-scale-2", options).first == cv::Vec2d(600, 400),
            "a cropped Scale 2 pass-through of a 300 x 200 dpi page is not 600 x 400 dpi");
}

// Tilted, as an upright rectangle is taken for a flat scan.
cv::Mat photographedLines(const std::string &text) {
    cv::Mat image(900, 700, CV_8UC3, cv::Scalar(60, 70, 80));
    cv::fillConvexPoly(image, std::vector<cv::Point>{{80, 45}, {640, 65}, {620, 855}, {65, 840}},
                       cv::Scalar(210, 225, 235), cv::LINE_AA);
    for (int row = 0; row < 14; ++row)
        cv::putText(image, text + std::to_string(row), {110, 120 + row * 50},
                    cv::FONT_HERSHEY_SIMPLEX, .7, cv::Scalar::all(30), 2, cv::LINE_AA);
    return image;
}

void checkCachedContentMeasurement(const fs::path &folder) {
    const auto image = photographedLines("CONTENT MEASURED ");
    const auto source = folder / "cached-content.tif";
    writeTiff(source, image, {});
    AnalysisOptions analysis;
    analysis.page_count = 1;
    analysis.music = false;
    analysis.crinkled = false;
    const auto document = openDocument(source, analysis);
    RenderOptions content;
    content.crop = "content";
    content.layer_crops = false;
    const auto canvas = planCanvas(document, 0, content);
    const auto measured = detail::preparedPage(*document.render_cache, document, 0)->content;
    require(measured && canvas.crop.value("mode", "") == "content" &&
                measured->content.diagnostics.value("components", 0) > 0,
            "the content crop's page has no measured ink");
    require(!measured->content.diagnostics.contains("component_bounds") &&
                !canvas.crop.at("detection").contains("component_bounds"),
            "a content crop's kept measurement held a box for each ink component");
}

void checkKeptPlans(const fs::path &folder) {
    using detail::preparedPage;
    const auto bits = [](double a, double b) { return std::memcmp(&a, &b, sizeof a) == 0; };
    const std::function<void(json &)> untimed = [&](json &value) {
        if (value.is_object()) {
            for (auto it = value.begin(); it != value.end();)
                if (it.key().size() >= 7 &&
                    it.key().compare(it.key().size() - 7, 7, "seconds") == 0)
                    it = value.erase(it);
                else
                    untimed(*it++);
        } else if (value.is_array())
            for (auto &item : value)
                untimed(item);
    };
    const auto same = [&](const Canvas &a, const Canvas &b, bool timed) {
        auto first = a.crop, second = b.crop;
        if (!timed)
            for (auto *crop : {&first, &second})
                if (crop->is_object() && crop->contains("evidence"))
                    untimed((*crop)["evidence"]);
        bool warnings = a.warnings.size() == b.warnings.size();
        for (std::size_t i = 0; warnings && i < a.warnings.size(); ++i)
            warnings =
                a.warnings[i] == b.warnings[i] && a.warnings[i].text() == b.warnings[i].text();
        const bool footprint =
            a.crop_footprint.has_value() == b.crop_footprint.has_value() &&
            (!a.crop_footprint || (bits(a.crop_footprint->x, b.crop_footprint->x) &&
                                   bits(a.crop_footprint->y, b.crop_footprint->y) &&
                                   bits(a.crop_footprint->width, b.crop_footprint->width) &&
                                   bits(a.crop_footprint->height, b.crop_footprint->height)));
        const bool mask =
            a.page_mask.empty() == b.page_mask.empty() &&
            (a.page_mask.empty() || (a.page_mask.size() == b.page_mask.size() &&
                                     a.page_mask.type() == b.page_mask.type() &&
                                     cv::norm(a.page_mask, b.page_mask, cv::NORM_INF) == 0));
        return bits(a.origin.x, b.origin.x) && bits(a.origin.y, b.origin.y) &&
               bits(a.minimum.x, b.minimum.x) && bits(a.minimum.y, b.minimum.y) &&
               bits(a.maximum.x, b.maximum.x) && bits(a.maximum.y, b.maximum.y) &&
               bits(a.ppu, b.ppu) && bits(a.yppu, b.yppu) && bits(a.height_ratio, b.height_ratio) &&
               bits(a.output_scale, b.output_scale) &&
               bits(a.conservative_ppu, b.conservative_ppu) &&
               a.explicit_width == b.explicit_width && a.size == b.size &&
               a.unrotated_size == b.unrotated_size && a.quarter_turns == b.quarter_turns &&
               first == second && first.dump() == second.dump() &&
               a.crop_failure_code == b.crop_failure_code && warnings && footprint && mask;
    };
    const auto image = photographedLines("PLANS KEPT ");
    const auto source = folder / "kept-plans.tif";
    writeTiff(source, image, {});
    AnalysisOptions analysis;
    analysis.page_count = 1;
    analysis.music = false;
    analysis.crinkled = false;
    auto document = openDocument(source, analysis);
    const auto fresh = [&](const Document &of) {
        auto copy = of;
        copy.render_cache = detail::makeDocumentRenderCache();
        return copy;
    };
    const auto kept = [&](const Document &of, const RenderOptions &options) {
        const auto page = preparedPage(*of.render_cache, of, 0);
        const auto key = detail::planKey(of, 0, detail::planInputs(options));
        std::lock_guard<std::mutex> lock(page->mutex);
        for (const auto &plan : page->plans)
            if (plan.key == key)
                return std::optional<detail::PlannedCanvas>(plan);
        return std::optional<detail::PlannedCanvas>();
    };
    RenderOptions content;
    content.crop = "content";
    content.extra_crop_margin = 6;
    content.crop_background = "paper";
    auto tight = content, loose = content;
    tight.crop = "tight";
    loose.crop = "loose";
    tight.extra_crop_margin = loose.extra_crop_margin = 0;
    tight.crop_background = loose.crop_background = "photographed";
    const auto planned = planCanvas(document, 0, content);
    require(same(planCanvas(document, 0, content), planned, true),
            "a page's plan, planned again, is not the plan it kept");
    require(same(planCanvas(fresh(document), 0, content), planned, false),
            "a page's kept plan is not the plan of a fresh document");
    const auto inner_tight = kept(document, tight), inner_loose = kept(document, loose);
    require(inner_tight && inner_loose && !inner_tight->asked && !inner_loose->asked &&
                inner_tight->canvas && inner_loose->canvas,
            "a content crop's inner plans were not kept");
    const auto plans_before = preparedPage(*document.render_cache, document, 0)->plans.size();
    const auto planned_tight = planCanvas(document, 0, tight);
    require(same(planned_tight, detail::rotatedCanvas(*inner_tight->canvas, 0), true) &&
                preparedPage(*document.render_cache, document, 0)->plans.size() == plans_before,
            "a page's Tight crop was not its content crop's inner plan");
    require(kept(document, tight)->asked && kept(document, tight)->kept,
            "a content crop's inner plan, asked for itself, was not kept compactly");
    require(same(planned_tight, planCanvas(fresh(document), 0, tight), false),
            "a content crop's inner plan is not the plan of a fresh document");
    auto turned = content;
    turned.quarter_turns = 1;
    turned.gpu = !content.gpu;
    turned.synthesize_paper = !content.synthesize_paper;
    const auto turned_plan = planCanvas(document, 0, turned);
    require(turned_plan.quarter_turns == 1 &&
                turned_plan.size == cv::Size(planned.size.height, planned.size.width) &&
                preparedPage(*document.render_cache, document, 0)->plans.size() == plans_before,
            "a page turned was planned again");
    auto custom = document;
    const auto whole = planCanvas(document, 0, {});
    const std::array<double, 4> bounds{
        whole.origin.x + 30 / whole.ppu, whole.origin.y + 40 / whole.yppu,
        whole.origin.x + 400 / whole.ppu, whole.origin.y + 500 / whole.yppu};
    setCustomCrop(custom, 0, bounds);
    const auto custom_plan = planCanvas(custom, 0, content);
    require(custom_plan.crop.value("mode", "") == "manual" &&
                same(custom_plan, planCanvas(fresh(custom), 0, content), false),
            "a custom crop's plan is not its own");
    custom.pages[0].custom_crop_active = false;
    require(same(planCanvas(custom, 0, content), planned, true),
            "a page's automatic crop, its custom crop kept, is not the plan it was");
    auto cancelled = fresh(document);
    int checks = 0;
    PipelineCallbacks cancelling;
    cancelling.cancelled = [&] { return ++checks > 6; };
    try {
        (void)planCanvas(cancelled, 0, content, cancelling);
        require(false, "the plan was not cancelled");
    } catch (const OperationCancelled &) {
    }
    require(!kept(cancelled, content), "a cancelled plan was kept");
    const auto saved = savedPlan(document, 0, content);
    auto &memory = detail::CacheMemory::instance();
    const auto budget = memory.budget();
    memory.setBudget(0);
    memory.setBudget(budget);
    const auto page = preparedPage(*document.render_cache, document, 0);
    const auto evicted = kept(document, content);
    require(!page->layers && !page->paper && !page->page_evidence && evicted && evicted->kept &&
                !evicted->canvas && !kept(document, loose),
            "an eviction did not keep the plans asked for, compactly, and drop the rest");
    require(page->residency->bytes() > 0 && page->residency->bytes() < (std::size_t(1) << 20),
            "the plans kept past an eviction were not accounted, or were not small");
    require(same(planCanvas(document, 0, content), planned, true) &&
                same(planCanvas(document, 0, tight), planned_tight, true) && !page->layers &&
                !page->paper && !page->page_evidence,
            "a plan kept past an eviction was planned again, or is not the plan it was");
    require(saved.has_value(), "a page's plan could not be saved");
    auto restored = fresh(document);
    require(restorePlan(restored, 0, content, [&] { return saved; }),
            "a saved plan was not restored");
    const auto restored_page = preparedPage(*restored.render_cache, restored, 0);
    require(same(planCanvas(restored, 0, content), planned, true) && !restored_page->layers &&
                !restored_page->paper,
            "a restored plan was planned again, or is not the plan saved");
    auto other = content;
    other.extra_crop_margin = 7;
    auto moved = fresh(document);
    const auto &handle = moved.pages[0].controls.front();
    moveControlPoint(moved, 0, handle.id, handle.position + cv::Point2d(.002, .002));
    auto damaged = *saved;
    damaged[damaged.size() / 2] ^= 1;
    for (const auto &[name, refused] : std::vector<std::pair<std::string, bool>>{
             {"another margin", !restorePlan(fresh(document), 0, other, [&] { return saved; })},
             {"an edited page", !restorePlan(moved, 0, content, [&] { return saved; })},
             {"damaged bytes", !restorePlan(fresh(document), 0, content, [&] { return damaged; })}})
        require(refused, "a saved plan was restored for " + name);
}

void checkCropModel(const fs::path &folder) {
    cv::Mat photograph(900, 700, CV_8UC3, cv::Scalar(60, 70, 80));
    cv::rectangle(photograph, {70, 50}, {630, 850}, cv::Scalar(210, 225, 235), cv::FILLED);
    for (int row = 0; row < 14; ++row)
        cv::putText(photograph, "CROP MODEL " + std::to_string(row), {110, 120 + row * 50},
                    cv::FONT_HERSHEY_SIMPLEX, .7, cv::Scalar::all(30), 2, cv::LINE_AA);
    const auto work = folder / "crop-model";
    fs::remove_all(work);
    fs::create_directories(work);
    std::vector<fs::path> sources;
    for (const char *name : {"custom.tif", "automatic.tif", "waiting.tif"}) {
        sources.push_back(work / name);
        writeTiff(sources.back(), photograph, {});
    }
    AnalysisOptions analysis;
    analysis.page_count = 1;
    analysis.music = false;
    analysis.crinkled = false;
    const auto document = openDocument(sources[0], analysis);
    RenderOptions tight;
    tight.crop = "tight";
    const auto automatic = planCanvas(document, 0, tight), whole = planCanvas(document, 0, {});
    require(!automatic.crop.is_null() && automatic.crop.value("mode", "") != "manual" &&
                automatic.crop_failure_code.empty() && automatic.size != whole.size,
            "the crop model's page was not found");
    const cv::Point2d origin = whole.origin, span((whole.size.width - 1) / whole.ppu,
                                                  (whole.size.height - 1) / whole.yppu);
    const std::array<double, 4> rectangle{origin.x + .25 * span.x, origin.y + .3 * span.y,
                                          origin.x + .6 * span.x, origin.y + .7 * span.y};
    const auto rectangle_size = customCropSize(whole, rectangle, tight);

    auto page = document;
    setCustomCrop(page, 0, rectangle);
    require(page.pages[0].custom_crop_active && planCanvas(page, 0, tight).size == rectangle_size &&
                planCanvas(page, 0, tight).crop.value("mode", "") == "manual",
            "a Custom page was not cropped with its custom crop");
    page.pages[0].custom_crop_active = false;
    const auto kept = planCanvas(page, 0, tight);
    require(page.pages[0].custom_crop == rectangle && kept.size == automatic.size &&
                cv::norm(kept.origin - automatic.origin) < 1e-9 &&
                kept.crop.value("mode", "") != "manual",
            "a page cropping automatically did not use its automatic crop");
    require(planCanvas(page, 0, {}).crop.is_null() && planCanvas(page, 0, {}).size == whole.size,
            "a page kept its custom crop as its crop with no automatic crop");
    page.pages[0].custom_crop_active = true;
    require(planCanvas(page, 0, tight).size == rectangle_size,
            "a page made Custom again lost its custom crop");
    auto unmade = document;
    unmade.pages[0].custom_crop_active = true;
    require(planCanvas(unmade, 0, tight).crop.is_null() &&
                planCanvas(unmade, 0, tight).size == whole.size,
            "a page Custom without a custom crop was cropped");
    const auto exported = [&](const Document &cropped, const std::string &name) {
        const auto written = exportDocument(cropped, work / name, tight);
        require(written.size() == 1, "a crop model export failed");
        return written[0].size;
    };
    require(exported(page, "custom-export.tif") == rectangle_size,
            "a Custom page did not export with its custom crop");
    page.pages[0].custom_crop_active = false;
    require(exported(page, "automatic-export.tif") == automatic.size,
            "a page cropping automatically did not export with its automatic crop");
    page.pages[0].custom_crop_active = true;

    ProjectImage image(std::make_shared<Document>(document), tight);
    applyPageCrop(image, 0, {1, false, rectangle, 5, "white"});
    auto crop = pageCrop(image, 0);
    require(crop.choice() == 1 && crop.automatic == 1 && !crop.custom && crop.bounds == rectangle &&
                crop.extra_crop_margin == 5 && crop.background == "white" &&
                image.renderOptions(0).crop == "tight" &&
                !image.document->pages[0].custom_crop_active,
            "an automatic crop did not keep the page's custom crop");
    crop.custom = true;
    applyPageCrop(image, 0, crop);
    require(pageCrop(image, 0).choice() == 3 && image.renderOptions(0).crop == "tight" &&
                image.document->pages[0].custom_crop == rectangle,
            "a Custom crop did not keep the page's automatic crop");
    {
        auto reanalyzed = image;
        auto options = reanalyzed.analysisOptions(0);
        options.analysis_size = 2048;
        reanalyzeProjectPage(reanalyzed, 0, options);
        require(reanalyzed.document->pages[0].custom_crop_active &&
                    !reanalyzed.document->pages[0].custom_crop &&
                    reanalyzed.renderOptions(0).crop == "tight",
                "a new analysis did not keep whether the page is Custom");
        options.orientation = options.orientation ? std::nullopt : std::optional<int>(0);
        reanalyzeProjectPage(reanalyzed, 0, options);
        require(reanalyzed.document->pages[0].custom_crop_active,
                "a new orientation did not keep whether the page is Custom");
    }

    const auto documentOf = [&](std::size_t index) {
        auto opened = std::make_shared<Document>(document);
        opened->source_path = fs::weakly_canonical(sources[index]);
        return opened;
    };
    BatchProject project;
    project.images.emplace_back(documentOf(0), tight, 0);
    applyPageCrop(project.images[0], 0, {1, true, rectangle, 0, "transparent"});
    project.images.emplace_back(documentOf(1), tight, 0);
    applyPageCrop(project.images[1], 0, {2, false, rectangle, 0, "transparent"});
    project.images.emplace_back(documentOf(2), tight, 0);
    applyPageCrop(project.images[2], 0, {4, true, std::nullopt, 0, "transparent"});
    const auto path = work / "crop-model.dewarper";
    saveProject(path, project);
    const auto expect = [&](const Project &opened, const std::vector<CropSettings> &crops,
                            const std::string &what) {
        require(opened.images.size() == crops.size(), what + ": images were lost");
        for (std::size_t index = 0; index < crops.size(); ++index) {
            const auto found = pageCrop(opened.images[index], 0);
            require(found.custom == crops[index].custom &&
                        found.automatic == crops[index].automatic &&
                        found.bounds.has_value() == crops[index].bounds.has_value() &&
                        (!found.bounds || cv::norm(cv::Vec4d(found.bounds->data()) -
                                                   cv::Vec4d(crops[index].bounds->data())) < 1e-9),
                    what + ": image " + std::to_string(index) + " opened with the crop " +
                        std::to_string(found.choice()) + " (automatic " +
                        std::to_string(found.automatic) + ")");
        }
    };
    expect(BatchProject(loadProject(path)),
           {{1, true, rectangle}, {2, false, rectangle}, {4, true, std::nullopt}},
           "a project saved and opened again");
    {
        auto with_default = readProjectJson(path);
        with_default["gui_state"]["import_defaults"]["custom_crop"] = true;
        const auto default_path = work / "custom-default.dewarper";
        writeProjectJson(default_path, with_default);
        const BatchProject opened(loadProject(default_path));
        expect(opened, {{1, true, rectangle}, {2, false, rectangle}, {4, true, std::nullopt}},
               "a project made with the Custom default");
        const auto resaved_path = work / "custom-default-saved.dewarper";
        saveProject(resaved_path, opened);
        require(readProjectJson(resaved_path)
                    .at("gui_state")
                    .at("import_defaults")
                    .value("custom_crop", false),
                "a project made with the Custom default lost it when saved");
    }

    auto earlier = readProjectJson(path);
    for (auto &saved : earlier.at("images")) {
        auto &saved_page = saved.at("document").at("pages").at(0);
        const bool custom = saved_page.at("custom_crop_active").get<bool>();
        saved_page.erase("custom_crop_active");
        if (!custom)
            saved_page["custom_crop"] = nullptr;
        for (auto *rendering :
             {&saved.at("page_rendering").at(0), &saved.at("document").at("render")})
            if (custom)
                (*rendering)["crop"] = "";
    }
    const auto waiting_key = cropModeKey(BatchProject(loadProject(path)).images[2], 0);
    earlier["gui_state"]["custom_crop_modes"] = {{waiting_key, true}};
    const auto earlier_path = work / "earlier.dewarper";
    writeProjectJson(earlier_path, earlier);
    const BatchProject built_in(loadProject(earlier_path));
    expect(built_in, {{0, true, rectangle}, {2, false, std::nullopt}, {0, true, std::nullopt}},
           "an earlier project with the built-in defaults");
    require(!built_in.gui_state.contains("custom_crop_modes"),
            "an earlier project kept its record of Custom pages beside their own");
    ProjectDefaults defaults;
    defaults.rendering.crop = "content";
    expect(BatchProject(loadProject(earlier_path, {}, defaults), defaults),
           {{4, true, rectangle}, {2, false, std::nullopt}, {4, true, std::nullopt}},
           "an earlier project with the caller's defaults");
    require(planCanvas(*built_in.images[0].document, 0, built_in.images[0].renderOptions(0)).size ==
                    customCropSize(whole, rectangle, built_in.images[0].renderOptions(0)) &&
                planCanvas(*built_in.images[2].document, 0, built_in.images[2].renderOptions(0))
                    .crop.is_null(),
            "an earlier project's Custom pages did not crop as they did");

    PendingImage waiting;
    waiting.source = document.source_path;
    waiting.inspected = true;
    waiting.crop_mode = 3;
    waiting.automatic_crop_mode = 1;
    const auto restored = pendingImageFromJson(pendingImageJson(waiting));
    require(restored.crop_mode == 3 && restored.automatic_crop_mode == 1,
            "a waiting image lost the automatic crop behind its Custom crop");
    auto invalid = pendingImageJson(waiting);
    invalid["automatic_crop_mode"] = 3;
    bool refused = false;
    try {
        pendingImageFromJson(invalid);
    } catch (const std::runtime_error &) {
        refused = true;
    }
    require(refused, "a waiting image's automatic crop was accepted as Custom");
    for (const bool custom_default : {false, true}) {
        BatchProject batch;
        ProjectDefaults batch_defaults;
        batch_defaults.rendering.crop = "loose";
        initializeProjectDefaults(batch, batch_defaults);
        require(!batch.gui_state.at("import_defaults").contains("custom_crop"),
                "a new project recorded a Custom crop default");
        if (custom_default)
            batch.gui_state["import_defaults"]["custom_crop"] = true;
        auto pending = waiting;
        if (custom_default) {
            pending.crop_mode.reset();
            pending.automatic_crop_mode.reset();
        }
        batch.pending_images.push_back(pending);
        ProjectImage corrected(std::make_shared<Document>(document),
                               importSettings(batch, pending).rendering);
        require(mergeCorrectedImage(batch, corrected, std::nullopt),
                "a waiting image was not corrected");
        const auto merged = pageCrop(batch.images.back(), 0);
        require(merged.custom && !merged.bounds && merged.automatic == (custom_default ? 2 : 1) &&
                    !batch.gui_state.contains("custom_crop_modes"),
                std::string("a corrected image did not become Custom ") +
                    (custom_default ? "by default" : "as chosen"));
    }
    for (const bool before : {false, true}) {
        auto unusable = readProjectJson(before ? earlier_path : path);
        const double angle = 1.5;
        unusable["images"][0]["document"]["pages"][0]["model"]["rotation"] = {
            std::cos(angle),  0., std::sin(angle), 0., 1., 0.,
            -std::sin(angle), 0., std::cos(angle)};
        const auto unusable_path = work / "unusable.dewarper";
        writeProjectJson(unusable_path, unusable);
        const BatchProject reopened(loadProject(unusable_path));
        const auto found = std::find_if(
            reopened.pending_images.begin(), reopened.pending_images.end(),
            [&](const PendingImage &entry) { return entry.source.filename() == "custom.tif"; });
        require(reopened.images.size() == 2 && found != reopened.pending_images.end() &&
                    found->crop_mode == 3 &&
                    found->automatic_crop_mode == (before ? std::nullopt : std::optional<int>(1)),
                "an image corrected again lost its Custom crop");
    }
    {
        BatchProject layered;
        layered.images.emplace_back(documentOf(0), tight, 0);
        applyPageCrop(layered.images[0], 0, {4, false, rectangle, 0, "white"});
        layered.images[0].renderOptions(0).crop = "content-layer";
        for (const auto &[index, mode, automatic] :
             std::vector<std::tuple<std::size_t, int, std::optional<int>>>{{1, 5, std::nullopt},
                                                                           {2, 3, 5}}) {
            PendingImage pending;
            pending.source = fs::weakly_canonical(sources[index]);
            pending.inspected = true;
            pending.crop_mode = mode;
            pending.automatic_crop_mode = automatic;
            layered.pending_images.push_back(pending);
        }
        layered.storePendingImages();
        const auto layered_path = work / "content-layer.dewarper";
        saveProject(layered_path, layered);
        const BatchProject reopened(loadProject(layered_path));
        const auto crop = pageCrop(reopened.images.at(0), 0);
        require(reopened.images.size() == 1 && crop.automatic == 4 && !crop.custom && crop.bounds &&
                    cv::norm(cv::Vec4d(crop.bounds->data()) - cv::Vec4d(rectangle.data())) < 1e-9 &&
                    reopened.images[0].renderOptions(0).crop == "content" &&
                    reopened.pending_images.size() == 2 &&
                    reopened.pending_images[0].crop_mode == 4 &&
                    !reopened.pending_images[0].automatic_crop_mode &&
                    reopened.pending_images[1].crop_mode == 3 &&
                    reopened.pending_images[1].automatic_crop_mode == 4,
                "a project's content layer crops did not become content boxes");
        require(importSettings(reopened, reopened.pending_images[0]).rendering.crop == "content" &&
                    importSettings(reopened, reopened.pending_images[1]).rendering.crop ==
                        "content",
                "a waiting image's content box was not its correction's");
        for (const char *key : {"crop_mode", "automatic_crop_mode"}) {
            auto beyond = pendingImageJson(reopened.pending_images[0]);
            beyond[key] = 6;
            bool refused = false;
            try {
                pendingImageFromJson(beyond);
            } catch (const std::runtime_error &) {
                refused = true;
            }
            require(refused,
                    std::string("a waiting image's ") + key + " beyond the crops was accepted");
        }
        RenderOptions render;
        render.crop = "content-layer";
        const auto session = work / "content-layer-session.dewarper";
        saveSession(session, document, render);
        RenderOptions restored;
        loadSession(session, &restored);
        require(restored.crop == "content",
                "a session's content layer crop did not become a content box");
    }
}

void checkLayerContentCrops(const fs::path &folder) {
    const auto page_photo = [](bool pencil) {
        cv::Mat image(1000, 760, CV_8UC3, cv::Scalar(70, 90, 110));
        cv::rectangle(image, {80, 60}, {680, 940}, cv::Scalar(215, 225, 232), cv::FILLED);
        cv::Mat grain(image.size(), CV_16SC3);
        cv::RNG random(11);
        random.fill(grain, cv::RNG::NORMAL, cv::Scalar::all(0), cv::Scalar::all(2.));
        cv::Mat noisy;
        image.convertTo(noisy, CV_16SC3);
        noisy += grain;
        noisy.convertTo(image, CV_8UC3);
        if (pencil)
            for (int row = 0; row < 6; ++row) {
                std::vector<cv::Point> stroke;
                for (int t = 0; t <= 60; ++t)
                    stroke.emplace_back(200 + t * 6,
                                        300 + row * 70 + static_cast<int>(12 * std::sin(t / 3.)));
                cv::polylines(image, stroke, false, cv::Scalar(120, 118, 115), 3, cv::LINE_AA);
            }
        return image;
    };
    RenderOptions render;
    render.crop = "content";
    render.layer_crops = true;
    AnalysisOptions analysis;
    analysis.page_count = 1;
    analysis.crinkled = false;
    const auto blank_source = folder / "layer-content-blank.tif";
    writeTiff(blank_source, page_photo(false), {});
    const auto blank =
        exportDocument(openDocument(blank_source, analysis), folder / "layer-blank.tif", render);
    require(blank.size() == 1 && blank[0].size == cv::Size(1, 1),
            "a blank page's layer content crop is not one pixel");
    const auto pencil_source = folder / "layer-content-pencil.tif";
    writeTiff(pencil_source, page_photo(true), {});
    const auto pencilled =
        exportDocument(openDocument(pencil_source, analysis), folder / "layer-pencil.tif", render);
    require(pencilled.size() == 1 && pencilled[0].size.width > 200 &&
                pencilled[0].size.height > 200,
            "a page with only pencil on it lost its pencil from the layer content crop");
}

void checkProjectCropAlgorithm(const fs::path &folder) {
    const auto source = folder / "layer-content-pencil.tif";
    AnalysisOptions analysis;
    analysis.page_count = 1;
    analysis.crinkled = false;
    RenderOptions paper;
    paper.crop = "tight";
    paper.layer_crops = false;
    auto layers = paper;
    layers.layer_crops = true;
    const auto document = std::make_shared<Document>(openDocument(source, analysis));
    const auto work = folder / "crop-algorithm";
    fs::remove_all(work);
    fs::create_directories(work);
    const auto single = [&](const RenderOptions &options, const std::string &name) {
        const auto written = exportDocument(*document, work / name, options);
        require(written.size() == 1, "a single export of the crop algorithm fixture failed");
        return cv::imread(written[0].output.string(), cv::IMREAD_UNCHANGED);
    };
    const auto paper_crop = single(paper, "paper.tif"), layer_crop = single(layers, "layers.tif");
    require(paper_crop.size() != layer_crop.size(),
            "the crop algorithm fixture crops alike with both algorithms");
    BatchProject project;
    project.images.emplace_back(document, paper, 0);
    project.gui_state["export_destination"] = static_cast<int>(ExportDestination::SelectedFolder);
    setLayerCrops(project, true);
    require(project.images[0].renderOptions(0).layer_crops,
            "a page did not take its project's cropping algorithm");
    const auto path = work / "layers.dewarper";
    saveProject(path, project);
    require(readProjectJson(path).value("crop_algorithm", "") == "layers",
            "a project did not record its cropping algorithm");
    const auto exported = [&](BatchProject opened, const std::string &name) {
        opened.output_directory = work / name;
        fs::create_directories(opened.output_directory);
        opened.gui_state["export_destination"] =
            static_cast<int>(ExportDestination::SelectedFolder);
        const auto plan = planExport(opened, [](const SourceKey &) { return true; }, {});
        require(plan.jobs.size() == 1, "the crop algorithm project was not planned for export");
        const auto outcome = exportPlannedImage(opened, plan, plan.jobs[0], {});
        require(outcome.files.size() == 1, "the crop algorithm project was not exported");
        return cv::imread(outcome.files[0].string(), cv::IMREAD_UNCHANGED);
    };
    const auto same = [](const cv::Mat &a, const cv::Mat &b) {
        return a.size() == b.size() && a.type() == b.type() && cv::norm(a, b, cv::NORM_INF) == 0;
    };
    BatchProject reopened(loadProject(path));
    require(reopened.layer_crops && reopened.images[0].renderOptions(0).layer_crops,
            "a project lost its cropping algorithm");
    require(same(exported(reopened, "project-layers"), layer_crop),
            "a project with layer crops did not export as a single layer-cropped export");
    auto older = readProjectJson(path);
    older.erase("crop_algorithm");
    const auto older_path = work / "older.dewarper";
    writeProjectJson(older_path, older);
    BatchProject built_in(loadProject(older_path));
    require(built_in.layer_crops && built_in.images[0].renderOptions(0).layer_crops,
            "a project without a cropping algorithm did not take the combined engine");
    require(same(exported(built_in, "project-older"), layer_crop),
            "a project without a cropping algorithm did not export with the combined engine");
    auto classic = readProjectJson(path);
    classic["crop_algorithm"] = "paper";
    const auto classic_path = work / "classic.dewarper";
    writeProjectJson(classic_path, classic);
    BatchProject switched(loadProject(classic_path));
    require(switched.layer_crops && switched.images[0].renderOptions(0).layer_crops,
            "a project saved with the paper outline's crops did not switch over");
    require(same(exported(switched, "project-paper"), layer_crop),
            "a project saved with the paper outline's crops did not export with the combined "
            "engine");
    saveProject(classic_path, switched);
    require(readProjectJson(classic_path).value("crop_algorithm", "") == "layers",
            "a project switched over was not saved so");
    SettingDefaults defaults;
    defaults.rendering.layer_crops = false;
    require(loadProject(older_path, {}, defaults).images[0].renderOptions(0).layer_crops,
            "a project took the caller's classic crops");
    const auto other_source = work / "waiting.tif";
    fs::copy_file(source, other_source, fs::copy_options::overwrite_existing);
    ProjectImage corrected(std::make_shared<Document>(openDocument(other_source, analysis)), paper,
                           0);
    PendingImage waiting;
    waiting.source = corrected.document->source_path;
    waiting.inspected = true;
    reopened.pending_images.push_back(waiting);
    require(importSettings(reopened, waiting).rendering.layer_crops,
            "a waiting image was not corrected with its project's cropping algorithm");
    require(mergeCorrectedImage(reopened, corrected, std::nullopt) &&
                reopened.images.back().renderOptions(0).layer_crops,
            "a corrected image did not take its project's cropping algorithm");
    for (const bool layer_crops : {true, false}) {
        BatchProject batch;
        batch.images.emplace_back(document, paper, 0);
        batch.gui_state["export_destination"] =
            static_cast<int>(ExportDestination::SourceSubfolder);
        batch.gui_state["overwrite_existing"] = true;
        setLayerCrops(batch, layer_crops);
        saveProject(work / (layer_crops ? "batch-layers.dewarper" : "batch-paper.dewarper"), batch);
    }
}

void checkTiffThumbnails(const fs::path &folder) {
    cv::Mat page(900, 640, CV_8UC3, cv::Scalar(235, 240, 245));
    for (int row = 0; row < 14; ++row)
        cv::putText(page, "THUMBNAIL CHECK " + std::to_string(row), {60, 90 + row * 55},
                    cv::FONT_HERSHEY_SIMPLEX, .8, cv::Scalar::all(30), 2, cv::LINE_AA);
    cv::Mat thumbnail, other = page.clone();
    cv::resize(page, thumbnail, {160, 225}, 0, 0, cv::INTER_AREA);
    cv::flip(other, other, 1);
    const auto write = [&](const fs::path &path,
                           const std::vector<std::pair<cv::Mat, uint32_t>> &frames) {
        std::unique_ptr<TIFF, decltype(&TIFFClose)> tiff(TIFFOpen(path.string().c_str(), "w"),
                                                         TIFFClose);
        require(bool(tiff), "cannot create thumbnail fixture");
        for (const auto &[pixels, subfile] : frames) {
            cv::Mat rgb;
            cv::cvtColor(pixels, rgb, cv::COLOR_BGR2RGB);
            TIFFSetField(tiff.get(), TIFFTAG_IMAGEWIDTH, uint32_t(rgb.cols));
            TIFFSetField(tiff.get(), TIFFTAG_IMAGELENGTH, uint32_t(rgb.rows));
            TIFFSetField(tiff.get(), TIFFTAG_SAMPLESPERPIXEL, 3);
            TIFFSetField(tiff.get(), TIFFTAG_BITSPERSAMPLE, 8);
            TIFFSetField(tiff.get(), TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_RGB);
            TIFFSetField(tiff.get(), TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
            TIFFSetField(tiff.get(), TIFFTAG_ROWSPERSTRIP, 32);
            if (subfile)
                TIFFSetField(tiff.get(), TIFFTAG_SUBFILETYPE, subfile);
            for (int row = 0; row < rgb.rows; ++row)
                require(TIFFWriteScanline(tiff.get(), rgb.ptr(row), row, 0) >= 0,
                        "cannot write thumbnail fixture");
            require(TIFFWriteDirectory(tiff.get()) == 1, "cannot finish thumbnail fixture page");
        }
    };
    const auto with_thumbnail = folder / "with-thumbnail.tif";
    write(with_thumbnail, {{page, 0}, {thumbnail, 0}});
    require(tiffThumbnails(with_thumbnail) == std::vector<std::size_t>{1},
            "a second page showing the first scaled down is not a thumbnail");
    require(inspectImageSource(with_thumbnail, true)->frames() == std::vector<std::size_t>{0} &&
                inspectImageSource(with_thumbnail, false)->frames() ==
                    (std::vector<std::size_t>{0, 1}),
            "ignoring thumbnails listed the wrong pages");
    cv::Mat lined = page.clone(), filtered;
    for (int y = 40; y < lined.rows - 40; y += 9)
        cv::line(lined, {40, y}, {lined.cols - 40, y}, cv::Scalar::all(60), 1);
    cv::resize(lined, filtered, thumbnail.size(), 0, 0, cv::INTER_LINEAR);
    const auto camera = folder / "camera-thumbnail.tif";
    write(camera, {{lined, 0}, {filtered, 0}});
    require(tiffThumbnails(camera) == std::vector<std::size_t>{1},
            "a thumbnail reduced with another filter was taken for a page");
    const auto marked = folder / "marked-thumbnail.tif";
    write(marked, {{page, 0}, {other, 0}, {thumbnail, FILETYPE_REDUCEDIMAGE}});
    require(tiffThumbnails(marked) == std::vector<std::size_t>{2},
            "a page marked as a reduced-resolution image is not a thumbnail");
    const auto two_pages = folder / "two-pages.tif";
    cv::Mat small_other;
    cv::resize(other, small_other, thumbnail.size(), 0, 0, cv::INTER_AREA);
    write(two_pages, {{page, 0}, {small_other, 0}});
    require(tiffThumbnails(two_pages).empty(),
            "a small second page showing something else was taken for a thumbnail");
    require(tiffThumbnails(folder / "crop-background.tif").empty(),
            "a single-page TIFF has a thumbnail");
}

void checkThumbnailRecoveryName(const fs::path &folder) {
    const auto source = folder / "with-thumbnail.tif";
    const auto listed = inspectImageSource(source, true)->frames();
    BatchProject project;
    project.pending_images.push_back({source, 0, listed.size(), true});
    ImportSettings settings;
    settings.analysis.page_count = 1;
    settings.analysis.music = false;
    settings.analysis.crinkled = false;
    require(mergeCorrectedImage(project, correctImage(readImage(source, 0), {source, 0}, settings),
                                std::nullopt),
            "the thumbnail fixture was not corrected");
    const auto name = imageOutputPath(*project.images.front().document).filename();
    require(name == "with-thumbnail.dewarped.tif",
            "an image whose thumbnail is left out exports under a page's name");
    const auto path = folder / "thumbnail-recovery.dewarper";
    saveProject(path, project);
    auto saved = readProjectJson(path);
    saved["images"][0]["document"]["pages"][0]["model"]["focal"] = -1;
    writeProjectJson(path, saved);
    BatchProject reopened(loadProject(path));
    require(reopened.images.empty() && reopened.pending_images.size() == 1 &&
                reopened.pending_images[0].frame_count == listed.size(),
            "an image corrected again counts its file's thumbnail");
    const auto waiting = reopened.pending_images[0];
    require(waiting.applied_settings && waiting.applied_settings->scale == "1" &&
                waiting.applied_settings->height == "1",
            "an image corrected again spells its whole-number scale or height unlike drafts");
    require(mergeCorrectedImage(reopened,
                                correctImage(readImage(source, 0), waiting.key(),
                                             importSettings(reopened, waiting)),
                                waiting.applied_settings) &&
                imageOutputPath(*reopened.images.front().document).filename() == name,
            "an image corrected again exports under another name");
}

void checkProjectRecovery(const fs::path &folder) {
    const auto source = folder / "crop-background.tif";
    AnalysisOptions analysis;
    analysis.page_count = 1;
    analysis.music = false;
    analysis.crinkled = false;
    const auto document = std::make_shared<Document>(openDocument(source, analysis));
    const auto second_source = folder / "recovery-second.tif";
    fs::copy_file(source, second_source, fs::copy_options::overwrite_existing);
    auto second = std::make_shared<Document>(*document);
    second->source_path = second_source;
    Project project;
    project.images.push_back({document, {}, 0});
    project.images.push_back({second, {}, 0});
    project.active_image = 1;
    project.gui_state["settings_drafts"] =
        json::array({{{"image", 0}, {"mode", 1}, {"page", 0}, {"height", "1.5"}},
                     {{"image", 1}, {"mode", 1}, {"page", 0}, {"height", "0.8"}}});
    const auto path = folder / "recovery.dewarper";
    saveProject(path, project);
    auto saved = readProjectJson(path);
    const double angle = 1.5;
    saved["images"][0]["document"]["pages"][0]["model"]["rotation"] = {
        std::cos(angle), 0., std::sin(angle), 0., 1., 0., -std::sin(angle), 0., std::cos(angle)};
    std::ofstream(path) << saved.dump();
    const auto reopened = loadProject(path);
    require(reopened.images.size() == 1 &&
                reopened.images[0].document->source_path.filename() == "recovery-second.tif",
            "a project with one unusable image lost the others");
    require(reopened.load_warnings.size() == 1 && reopened.load_warnings[0].englishLine().find(
                                                      "crop-background.tif") != std::string::npos,
            "an unusable image was dropped without a warning");
    const auto &waiting = reopened.gui_state.at("pending_images");
    require(waiting.size() == 1 &&
                fs::u8path(waiting[0].at("source").get<std::string>()).filename() ==
                    "crop-background.tif",
            "an unusable image does not wait to be corrected again");
    const auto &drafts = reopened.gui_state.at("settings_drafts");
    require(drafts.size() == 1 && drafts[0].at("image") == 0 && drafts[0].at("height") == "0.8",
            "settings drafts did not follow their images");
    require(reopened.active_image == 0, "the active image was not kept");

    project.active_image = 0;
    saveProject(path, project);
    auto reordered = readProjectJson(path);
    std::swap(reordered["images"][0], reordered["images"][1]);
    std::ofstream(path) << reordered.dump();
    const auto swapped = loadProject(path);
    require(swapped.images.size() == 2 &&
                swapped.current().document->source_path.filename() == "crop-background.tif",
            "the active image was not found by its source");
}

void checkProjectValidationCache(const fs::path &folder) {
    const auto source = folder / "validation-source.tif";
    fs::copy_file(folder / "crop-background.tif", source, fs::copy_options::overwrite_existing);
    AnalysisOptions options;
    options.page_count = 1;
    options.music = false;
    options.orientation = 0;
    Project original;
    original.images.emplace_back(std::make_shared<Document>(openDocument(source, options)),
                                 RenderOptions{});
    const auto path = folder / "validation.dewarper";
    saveProject(path, original);
    const auto saved = readProjectJson(path);
    std::map<std::string, json> certificates;
    std::size_t writes = 0;
    ProjectValidationCache cache;
    cache.read = [&](const std::string &key) -> std::optional<json> {
        const auto found = certificates.find(key);
        return found == certificates.end() ? std::nullopt : std::optional<json>(found->second);
    };
    cache.write = [&](const std::string &key, const json &value) {
        certificates[key] = value;
        ++writes;
    };
    const auto cold = loadProject(path, {}, {}, cache);
    require(cold.images.size() == 1 && cold.load_warnings.empty() && writes == 1,
            "successful project validation did not save its certificate");
    const auto certificate = certificates.begin()->second;
    std::size_t deferred_writes = 0;
    ProjectValidationCache deferred_cache;
    deferred_cache.write = [&](const std::string &, const json &) { ++deferred_writes; };
    const auto deferred =
        loadProject(path, {}, {}, deferred_cache, ProjectGeometryValidation::OnUse);
    require(
        deferred.images.size() == original.images.size() && deferred_writes == 0 &&
            deferred.images[0].document->validate_geometry_on_use &&
            analysisPixelsIfLoaded(*deferred.images[0].document).empty(),
        "deferred geometry loading lost images, decoded pixels, or certified unvalidated pages");
    const auto deferred_saved = folder / "validation-deferred-saved.dewarper";
    saveProject(deferred_saved, deferred);
    require(loadProject(deferred_saved).images.size() == original.images.size(),
            "saving a deferred project lost unloaded page records");
    const auto &deferred_document = *deferred.images[0].document;
    const auto prepared =
        detail::preparedPage(*deferred_document.render_cache, deferred_document, 0);
    require(prepared->canvas_geometry && detail::preparedPage(*deferred_document.render_cache,
                                                              deferred_document, 0) == prepared,
            "first geometry use did not retain its validated page preparation");
    const auto deferred_preview = renderPreview(deferred_document, 0, {}, {160, 200});
    const auto warm = loadProject(path, {}, {}, cache);
    require(writes == 1 && warm.load_warnings.empty() &&
                analysisPixelsIfLoaded(*warm.images[0].document).empty() &&
                sameHandles(cold.images[0].document->pages[0].controls,
                            warm.images[0].document->pages[0].controls),
            "warm project validation changed geometry, decoded pixels, or missed reuse");
    const auto cold_preview = renderPreview(*cold.images[0].document, 0, {}, {160, 200});
    const auto warm_preview = renderPreview(*warm.images[0].document, 0, {}, {160, 200});
    require(cold_preview.bgr.size() == warm_preview.bgr.size() &&
                cv::norm(cold_preview.bgr, warm_preview.bgr, cv::NORM_INF) == 0 &&
                deferred_preview.bgr.size() == warm_preview.bgr.size() &&
                cv::norm(deferred_preview.bgr, warm_preview.bgr, cv::NORM_INF) == 0,
            "cached project validation changed rendered pixels");
    certificates.begin()->second = {{"format", "broken"}};
    (void)loadProject(path, {}, {}, cache);
    require(writes == 2, "corrupt validation certificate did not trigger full validation");
    SettingDefaults changed;
    changed.analysis.analysis_size = 1234;
    (void)loadProject(path, {}, changed, cache);
    require(writes == 3, "project validation reused a certificate with different defaults");
    const auto moved = folder / "validation-moved.dewarper";
    fs::copy_file(path, moved, fs::copy_options::overwrite_existing);
    (void)loadProject(moved, {}, {}, cache);
    require(writes == 4, "project validation reused a certificate from another project path");
    auto obsolete = cache;
    obsolete.read = [certificate](const std::string &) -> std::optional<json> {
        auto stale = certificate;
        auto key = json::parse(stale.at("identity").get<std::string>());
        key["renderer"] = "older-backend";
        stale["identity"] = key.dump();
        return std::optional<json>{stale};
    };
    (void)loadProject(path, {}, {}, obsolete);
    require(writes == 5, "project validation reused a certificate from another backend");
    auto corrupt = saved;
    const double angle = 1.5;
    corrupt["images"][0]["document"]["pages"][0]["model"]["rotation"] = {
        std::cos(angle), 0., std::sin(angle), 0., 1., 0., -std::sin(angle), 0., std::cos(angle)};
    writeProjectJson(path, corrupt);
    const auto invalid_deferred =
        loadProject(path, {}, {}, deferred_cache, ProjectGeometryValidation::OnUse);
    require(invalid_deferred.images.size() == 1 && deferred_writes == 0,
            "deferred loading discarded a saved page before it was requested");
    const auto invalid_document = invalid_deferred.images[0].document;
    const std::vector<std::function<void()>> requests = {
        [&] { (void)planCanvas(*invalid_document, 0, {}); },
        [&] { (void)renderPreview(*invalid_document, 0, {}, {160, 200}); },
        [&] { (void)renderRegion(*invalid_document, 0, {}, {0, 0, 16, 20}, 1.); },
        [&] { (void)sourceToPage(*invalid_document, 0, {10., 20.}); },
        [&] { (void)exportDocument(*invalid_document, folder / "invalid-deferred.tif"); }};
    for (const auto &request : requests) {
        bool rejected_on_use = false;
        try {
            request();
        } catch (const std::runtime_error &) {
            rejected_on_use = true;
        }
        require(rejected_on_use, "invalid deferred geometry reached a page operation");
    }
    require(analysisPixelsIfLoaded(*invalid_document).empty(),
            "invalid deferred geometry decoded its source before rejection");
    auto oversized = saved;
    oversized["images"][0]["document"]["pages"][0]["model"]["pixel_scale"] = 1e100;
    const auto oversized_path = folder / "validation-oversized.dewarper";
    writeProjectJson(oversized_path, oversized);
    const auto oversized_deferred =
        loadProject(oversized_path, {}, {}, {}, ProjectGeometryValidation::OnUse);
    require(oversized_deferred.images.size() == 1,
            "deferred opening planned an unused oversized canvas");
    bool rejected_size = false;
    try {
        (void)sourceToPage(*oversized_deferred.images[0].document, 0, {10., 20.});
    } catch (const ExportTooLarge &) {
        rejected_size = true;
    }
    require(rejected_size && analysisPixelsIfLoaded(*oversized_deferred.images[0].document).empty(),
            "coordinate-only first use accepted an oversized deferred canvas");
    auto stale = cache;
    stale.read = [certificate](const std::string &) -> std::optional<json> {
        return std::optional<json>{certificate};
    };
    const auto refused = loadProject(path, {}, {}, stale);
    require(refused.images.empty() && refused.load_warnings.size() == 1 && writes == 5,
            "edited invalid geometry used an old certificate or was certified");
    writeProjectJson(path, saved);
    auto changing = cache;
    changing.read = [&](const std::string &) -> std::optional<json> {
        auto modified = saved;
        modified["created_with"] = "changed-during-load";
        writeProjectJson(path, modified);
        return std::optional<json>{certificate};
    };
    bool rejected = false;
    try {
        (void)loadProject(path, {}, {}, changing);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    require(rejected && writes == 5, "a changing project file was accepted or certified");
    writeProjectJson(path, saved);
    auto throwing = cache;
    throwing.read = [](const std::string &) -> std::optional<json> {
        throw std::runtime_error("cache unavailable");
    };
    throwing.write = [](const std::string &, const json &) {
        throw std::runtime_error("cache unavailable");
    };
    require(loadProject(path, {}, {}, throwing).images.size() == 1,
            "optional validation cache failure prevented opening the project");
    const auto unchanged = loadProject(path, {}, {}, cache);
    std::ofstream(source, std::ios::binary | std::ios::app) << 'x';
    (void)sourceImage(*unchanged.images[0].document);
    auto retouched = readImage(source, 0, 0).bgr;
    cv::rectangle(retouched, {4, 4}, {24, 24}, cv::Scalar::all(0), cv::FILLED);
    writeTiff(source, retouched, {});
    const auto reused = loadProject(path, {}, {}, cache);
    bool source_rejected = false;
    try {
        (void)sourceImage(*reused.images[0].document);
    } catch (const std::runtime_error &) {
        source_rejected = true;
    }
    require(source_rejected, "project validation reuse bypassed the source fingerprint guard");
}

void checkProjectCompression(const fs::path &folder) {
    const auto source = folder / "crop-background.tif";
    AnalysisOptions analysis;
    analysis.page_count = 1;
    analysis.music = false;
    analysis.crinkled = false;
    Project project;
    project.images.push_back({std::make_shared<Document>(openDocument(source, analysis)), {}, 0});
    const auto path = folder / "compressed.dewarper";
    saveProject(path, project);
    std::string bytes;
    {
        std::ifstream in(path, std::ios::binary);
        bytes.assign(std::istreambuf_iterator<char>(in), {});
    }
    require(bytes.size() > 4 && static_cast<unsigned char>(bytes[0]) == 0x28 &&
                static_cast<unsigned char>(bytes[3]) == 0xFD,
            "a saved project was not compressed");
    const auto data = readProjectJson(path);
    require(data.value("format", "") == "dewarper-project" && data.dump().size() > 2 * bytes.size(),
            "a compressed project did not read back, or was hardly smaller");
    const auto plain = folder / "plain.dewarper";
    std::ofstream(plain) << data.dump(2) << "\n";
    require(loadProject(plain).images.size() == 1, "a plain (alpha4) project did not open");
    const auto damaged = folder / "damaged.dewarper";
    std::ofstream(damaged, std::ios::binary) << bytes.substr(0, bytes.size() / 2);
    bool refused = false;
    try {
        (void)loadProject(damaged);
    } catch (const std::runtime_error &error) {
        refused = std::string(error.what()).find("damaged") != std::string::npos;
    }
    require(refused, "a damaged project was not refused as damaged");
    const auto renamed = folder / "compressed.dewarp";
    fs::copy_file(path, renamed, fs::copy_options::overwrite_existing);
    require(isProjectFile(renamed) && !isProjectFile(source) &&
                readProjectText(renamed, 64).size() == 64,
            "a compressed project was not recognized by its contents");
}

void checkEarlierReleaseFiles(const fs::path &folder, const std::string &release) {
    const auto data = fs::u8path(DEWARPER_TEST_DATA) / release;
    const auto work = folder / release;
    fs::create_directories(work);
    const auto page_image = release + "-page.tif";
    for (const auto &name : {page_image, release + "-waiting.tif"})
        fs::copy_file(data / page_image, work / name, fs::copy_options::overwrite_existing);
    const auto expanded = [&](const std::string &name) {
        auto text = readProjectText(data / (name + ".zst"), std::string::npos);
        const std::string placeholder = "@FOLDER@", place = work.generic_u8string();
        for (auto at = text.find(placeholder); at != std::string::npos;
             at = text.find(placeholder, at + place.size()))
            text.replace(at, placeholder.size(), place);
        return text;
    };
    const auto write = [&](const std::string &name, const std::string &text) {
        const auto path = work / fs::u8path(name);
        std::ofstream(path, std::ios::binary) << text;
        return path;
    };
    const auto first_byte = [](const fs::path &path) {
        std::ifstream in(path, std::ios::binary);
        return static_cast<unsigned char>(in.get());
    };
    const auto project_text = expanded(release + ".dewarper");
    const auto project_path = write(release + ".dewarper", project_text);
    require(first_byte(project_path) == '{' && isProjectFile(project_path),
            "the " + release + " project is not plain JSON, or not recognized");
    const BatchProject project(loadProject(project_path));
    require(project.images.size() == 1 && project.pending_images.size() == 1 &&
                project.load_warnings.empty() &&
                project.created_with == (release == "alpha3" ? "before alpha4" : release),
            "a " + release + " project did not open whole");
    const auto &pending = project.pending_images[0];
    require(pending.source.filename() == fs::u8path(release + "-waiting.tif") &&
                pending.applied_settings && pending.applied_settings->scale == "1.5" &&
                pending.applied_settings->pages == 1,
            "a " + release + " project's waiting image lost its settings");
    const auto &gui = project.gui_state;
    require(gui.at("settings_drafts").size() == 1 &&
                gui.at("settings_drafts")[0].value("scale", "") == "2" &&
                gui.at("import_defaults").value("analysis_size", 0) == 3000,
            "a " + release + " project's own records were lost");
    require(!gui.contains("custom_crop_modes") &&
                !project.images[0].document->pages.at(0).custom_crop_active,
            "a " + release + " project's crop modes were not read");
    const auto &page = project.images[0].document->pages.at(0);
    require(project.images[0].document->pages.size() == 1 && !page.controls.empty() &&
                !page.staves.empty(),
            "a " + release + " project's corrected page was not restored");
    require(project.images[0].renderOptions(0).crop_background == "photographed",
            "a " + release + " project's crops did not take the default background");
    ProjectDefaults application;
    application.rendering.crop_background = "white";
    application.rendering.extra_crop_margin = 12;
    application.analysis.orientation = 0;
    application.analysis.analysis_size = 2400;
    application.overwrite_existing = true;
    BatchProject defaulted(loadProject(project_path, {}, application), application);
    initializeProjectDefaults(defaulted, application);
    const auto &recorded = defaulted.gui_state.at("import_defaults");
    const auto &drafts = defaulted.gui_state.at("settings_drafts");
    const auto draft = settingsFromJson(
        drafts.at(0), settingsDraftOf(application.analysis, application.rendering));
    require(settingsFromJson({{"detect_orientation", true}}, draft).orientation == 0 &&
                settingsFromJson({{"detect_orientation", false}}).orientation == 1,
            "an alpha project's orientation setting was not read");
    require(
        defaulted.images.at(0).renderOptions(0).crop_background == "white" &&
            defaulted.images.at(0).renderOptions(0).extra_crop_margin == 0 &&
            recorded.at("crop_background") == "white" && recorded.at("extra_crop_margin") == 12 &&
            recorded.at("orientation") == 1 && recorded.at("analysis_size") == 3000 &&
            defaulted.gui_state.at("overwrite_existing") == true &&
            defaulted.gui_state.at("export_despite_warnings") == false && draft.orientation == 1 &&
            draft.scale == "2" && defaulted.pending_images.at(0).applied_settings->scale == "1.5",
        "a " + release + " project's missing settings did not take the caller's defaults");
    const auto again = work / "saved-again.dewarper";
    saveProject(again, project);
    require(first_byte(again) == 0x28 && readProjectJson(again).value("version", 0) == 7,
            "a project saved again was not compressed, or kept its version");
    const BatchProject reopened(loadProject(again));
    const auto &same = reopened.images.at(0).document->pages.at(0);
    require(reopened.pending_images.size() == 1 && reopened.gui_state == project.gui_state &&
                same.controls.size() == page.controls.size() &&
                cv::norm(same.model.rotation - page.model.rotation) < 1e-12 &&
                same.controls.back().position == page.controls.back().position,
            "a " + release + " project saved again did not open the same");
    std::string crlf;
    for (const char c : project_text)
        crlf += c == '\n' ? std::string("\r\n") : std::string(1, c);
    for (const auto &[name, text] : std::vector<std::pair<std::string, std::string>>{
             {"bom.json", "\xEF\xBB\xBF" + project_text},
             {"crlf.json", crlf},
             {"blank-lines.json", "\n\n  " + project_text}}) {
        const auto path = write(name, text);
        require(isProjectFile(path) && BatchProject(loadProject(path)).images.size() == 1,
                "a " + release + " project edited elsewhere (" + name + ") did not open");
    }
    auto later = readProjectJson(project_path);
    later["version"] = 8;
    later["last_saved_with"] = "beta9";
    const auto later_path = write("later.dewarper", later.dump());
    bool explained = false;
    try {
        (void)loadProject(later_path);
    } catch (const NewerProject &error) {
        explained = error.savedWith() == "beta9" &&
                    std::string(error.what()).find("later release of Dewarper (beta9)") !=
                        std::string::npos;
    }
    require(explained, "a later release's project was not refused as one");
    const auto session_path =
        write(release + "-session.dewarper", expanded(release + "-session.dewarper"));
    require(first_byte(session_path) == '{', "the " + release + " session is not plain JSON");
    RenderOptions render;
    const auto session = loadSession(session_path, &render);
    require(session.pages.size() == 1 && render.scale == 1.5 &&
                session.pages[0].controls.size() == page.controls.size(),
            "a " + release + " session did not open as saved");
    const auto session_again = work / "session-again.dewarper";
    saveSession(session_again, session, render);
    RenderOptions render_again;
    const auto reopened_session = loadSession(session_again, &render_again);
    require(first_byte(session_again) == 0x28 && render_again.scale == 1.5 &&
                readProjectJson(session_again).value("version", 0) == 7 &&
                reopened_session.pages.at(0).controls.size() == page.controls.size(),
            "a " + release + " session saved again did not open the same");
}

void checkMissingSources(const fs::path &folder) {
    const auto original = folder / "crop-background.tif";
    const auto before = folder / "sources-before", after = folder / "sources-after",
               other = folder / "sources-other";
    for (const auto &directory : {before, after, other})
        fs::remove_all(directory);
    fs::create_directories(before);
    fs::create_directories(other);
    for (const char *name : {"one.tif", "two.tif", "three.tif"})
        fs::copy_file(original, before / name);
    AnalysisOptions analysis;
    analysis.page_count = 1;
    analysis.music = false;
    analysis.crinkled = false;
    BatchProject project;
    for (const char *name : {"one.tif", "two.tif"})
        project.images.push_back(
            {std::make_shared<Document>(openDocument(before / name, analysis)), {}, 0});
    project.pending_images.push_back({comparablePath(before / "three.tif"), 0, 1, false});
    project.storePendingImages();
    const auto path = folder / "moved-sources.dewarper";
    saveProject(path, project);
    fs::rename(before, after);
    fs::create_directories(before);
    BatchProject reopened(loadProject(path));
    require(reopened.images.size() == 2 && reopened.pending_images.size() == 1 &&
                missingSources(reopened).size() == 3,
            "a project whose sources moved did not open with them missing");
    std::vector<Message> warnings;
    PipelineCallbacks callbacks;
    callbacks.warning = [&](const Message &warning) { warnings.push_back(warning); };
    const auto plan = planExport(reopened, [](const SourceKey &) { return true; }, callbacks);
    require(plan.jobs.empty() && plan.skipped == 3 && warnings.size() == 3 &&
                warnings[0].english().find("missing") != std::string::npos,
            "missing sources were not left out of an export, with warnings");
    cv::Mat different = cv::imread(original.string());
    cv::rectangle(different, {10, 10}, {60, 60}, cv::Scalar(0, 0, 255), cv::FILLED);
    cv::imwrite((other / "one.tif").string(), different);
    warnings.clear();
    require(locateMissingSources(reopened, {other / "one.tif"}, warnings).empty() &&
                warnings.size() == 1,
            "a file with other contents was taken for a missing source");
    warnings.clear();
    const auto relocations = locateMissingSources(reopened, {after / "two.tif"}, warnings);
    require(relocations.size() == 3 && warnings.empty(),
            "one file chosen did not find the other missing sources in its folder");
    applyRelocations(reopened, relocations);
    require(missingSources(reopened).empty() &&
                sourceImage(*reopened.images[0].document).bgr.size() ==
                    sourceImage(*reopened.images[1].document).bgr.size() &&
                reopened.pending_images[0].source.parent_path() == comparablePath(after),
            "relocated sources were not read from their new place");
}

void checkNegativeCropMargins(const fs::path &folder) {
    cv::Mat image(900, 700, CV_8UC3, cv::Scalar(60, 70, 80));
    cv::rectangle(image, {70, 50}, {630, 850}, cv::Scalar(210, 225, 235), cv::FILLED);
    for (int row = 0; row < 14; ++row)
        cv::putText(image, "NARROWER " + std::to_string(row), {110, 120 + row * 50},
                    cv::FONT_HERSHEY_SIMPLEX, .7, cv::Scalar::all(30), 2, cv::LINE_AA);
    const auto source = folder / "negative-margin.tif";
    writeTiff(source, image, {});
    AnalysisOptions analysis;
    analysis.page_count = 1;
    analysis.music = false;
    analysis.crinkled = false;
    const auto document = std::make_shared<Document>(openDocument(source, analysis));
    int warned = 0;
    PipelineCallbacks callbacks;
    callbacks.warning = [&](const Message &) { ++warned; };
    const auto exported = [&](const RenderOptions &options, const std::string &name) {
        const auto output = folder / ("negative-margin-" + name + ".tif");
        const auto pages = exportDocument(*document, output, options, {}, callbacks);
        require(pages.size() == 1, "an export with a negative margin wrote no page");
        return std::make_pair(cv::imread(output.string(), cv::IMREAD_UNCHANGED), pages[0]);
    };
    for (const std::string mode : {"tight", "loose", "content", "content-layer"}) {
        RenderOptions options;
        options.crop = mode;
        const auto plain = planCanvas(*document, 0, options);
        require(!plain.crop.is_null() && !plain.crop.value("blank", false) &&
                    plain.crop_failure_code.empty() && plain.size.width > 40 &&
                    plain.size.height > 40,
                "the " + mode + " crop found no page");
        options.extra_crop_margin = -9;
        const auto narrowed = planCanvas(*document, 0, options);
        require(narrowed.size == plain.size - cv::Size(18, 18) && narrowed.ppu == plain.ppu &&
                    narrowed.yppu == plain.yppu &&
                    cv::norm(narrowed.origin - plain.origin -
                             cv::Point2d(9. / plain.ppu, 9. / plain.yppu)) < 1e-9 &&
                    !narrowed.crop_footprint && !narrowed.crop.value("blank", false) &&
                    narrowed.crop.value("extra_margin_pixels", 0) == -9 &&
                    narrowed.warnings.size() == plain.warnings.size(),
                "a negative margin did not take its pixels off each side of the " + mode + " crop");
        options.crop_background = "photographed";
        const auto [narrow, narrow_page] = exported(options, mode + "-9");
        options.extra_crop_margin = 0;
        const auto [whole, whole_page] = exported(options, mode + "-0");
        require(narrow.size() == narrowed.size && narrow_page.size == narrowed.size &&
                    whole.size() == plain.size &&
                    cv::norm(narrow, whole(cv::Rect({9, 9}, narrowed.size)), cv::NORM_INF) <= 1,
                "the " + mode + " crop exported with a negative margin is not its own pixels");
        const int last = (std::min(plain.size.width, plain.size.height) - 1) / 2;
        options.extra_crop_margin = -last;
        const auto least = planCanvas(*document, 0, options);
        require(!least.crop.value("blank", false) &&
                    std::min(least.size.width, least.size.height) >= 1 &&
                    std::min(least.size.width, least.size.height) <= 2,
                "a negative margin that leaves a pixel left none of the " + mode + " crop");
        for (const auto &[margin, background] : std::vector<std::pair<int, const char *>>{
                 {-last - 1, "photographed"},
                 {-last - 1, "transparent"},
                 {-last - 1, "paper"},
                 {std::numeric_limits<int>::min(), "transparent"}}) {
            options.extra_crop_margin = margin;
            options.crop_background = background;
            warned = 0;
            const auto emptied = planCanvas(*document, 0, options, callbacks);
            require(emptied.size == cv::Size(1, 1) && emptied.crop.value("blank", false) &&
                        emptied.crop.value("emptied_by_margin", false) &&
                        emptied.crop.value("mode", "") == mode && emptied.warnings.empty() &&
                        emptied.crop_failure_code.empty() && emptied.page_mask.empty() &&
                        !emptied.crop_footprint,
                    "a margin that leaves nothing of the " + mode +
                        " crop is not a blank page's pixel");
            const auto preview = renderPreview(*document, 0, options, {380, 500}, callbacks);
            require(preview.bgr.size() == cv::Size(1, 1) && preview.alpha.empty() &&
                        preview.bgr.at<cv::Vec3b>(0, 0) == cv::Vec3b::all(255),
                    "a " + mode + " crop with nothing left did not preview white");
            const auto [pixel, page] =
                exported(options, mode + "-emptied-" + std::to_string(margin < -last - 1) + "-" +
                                      background);
            require(pixel.size() == cv::Size(1, 1) && pixel.type() == CV_8UC3 &&
                        pixel.at<cv::Vec3b>(0, 0) == cv::Vec3b::all(255) &&
                        page.size == cv::Size(1, 1) && page.warnings.empty() && warned == 0,
                    "a " + mode +
                        " crop with nothing left did not export as a blank "
                        "page does, quietly");
        }
    }
    const auto uncropped = planCanvas(*document, 0, {});
    const std::array<double, 4> box{
        uncropped.origin.x + 200 / uncropped.ppu, uncropped.origin.y + 300 / uncropped.yppu,
        uncropped.origin.x + 299 / uncropped.ppu, uncropped.origin.y + 379 / uncropped.yppu};
    auto custom = *document;
    setCustomCrop(custom, 0, box);
    for (const auto &[margin, size] : std::vector<std::pair<int, cv::Size>>{
             {0, {100, 80}}, {-10, {80, 60}}, {-39, {22, 2}}, {-40, {1, 1}}, {-41, {1, 1}}})
        for (const char *background : {"photographed", "white"}) {
            RenderOptions options;
            options.extra_crop_margin = margin;
            options.crop_background = background;
            const auto planned = planCanvas(custom, 0, options);
            require(planned.size == size && planned.crop.value("mode", "") == "manual" &&
                        planned.crop.value("blank", false) == (size == cv::Size(1, 1)) &&
                        customCropSize(uncropped, box, options) == size,
                    "a negative margin did not narrow a custom crop");
        }

    Project project;
    RenderOptions narrow;
    narrow.crop = "tight";
    narrow.extra_crop_margin = -12;
    project.images.push_back({document, narrow, 0});
    const auto second_source = folder / "negative-margin-second.tif";
    fs::copy_file(source, second_source, fs::copy_options::overwrite_existing);
    auto second = std::make_shared<Document>(*document);
    second->source_path = second_source;
    RenderOptions emptied = narrow;
    emptied.crop = "content";
    emptied.extra_crop_margin = std::numeric_limits<int>::min();
    project.images.push_back({second, emptied, 0});
    PendingImage waiting;
    waiting.source = folder / "negative-margin-waiting.tif";
    fs::copy_file(source, waiting.source, fs::copy_options::overwrite_existing);
    waiting.crop_mode = 2;
    waiting.extra_crop_margin = -7;
    project.gui_state["pending_images"] = json::array({pendingImageJson(waiting)});
    project.gui_state["import_defaults"] = {{"extra_crop_margin", -5}};
    const auto path = folder / "negative-margin.dewarper";
    saveProject(path, project);
    require(readProjectJson(path).value("version", 0) == 7,
            "a project with negative margins was not saved as version 7");
    const BatchProject reopened(loadProject(path));
    require(
        reopened.images.size() == 2 &&
            reopened.images[0].renderOptions(0).extra_crop_margin == -12 &&
            reopened.images[1].renderOptions(0).extra_crop_margin ==
                std::numeric_limits<int>::min() &&
            reopened.pending_images.size() == 1 &&
            reopened.pending_images[0].extra_crop_margin == -7 &&
            importDefaultsRendering(reopened.gui_state.at("import_defaults")).extra_crop_margin ==
                -5,
        "a project lost its negative crop margins");
    narrow.extra_crop_margin = 0;
    const auto tight = planCanvas(*document, 0, narrow);
    const auto &first = reopened.images[0];
    require(
        planCanvas(*first.document, 0, first.renderOptions(0)).size ==
                tight.size - cv::Size(24, 24) &&
            planCanvas(*reopened.images[1].document, 0, reopened.images[1].renderOptions(0)).size ==
                cv::Size(1, 1),
        "a reopened project's negative margins did not narrow its crops");
    auto saved = readProjectJson(path);
    const double angle = 1.5;
    saved["images"][0]["document"]["pages"][0]["model"]["rotation"] = {
        std::cos(angle), 0., std::sin(angle), 0., 1., 0., -std::sin(angle), 0., std::cos(angle)};
    std::ofstream(path) << saved.dump();
    const BatchProject recovered(loadProject(path));
    const auto again = std::find_if(
        recovered.pending_images.begin(), recovered.pending_images.end(),
        [&](const PendingImage &image) { return image.source.filename() == source.filename(); });
    require(recovered.images.size() == 1 && again != recovered.pending_images.end() &&
                again->extra_crop_margin == -12,
            "an image waiting to be corrected again lost its page's negative margin");
}

int main(int argc, char **argv) {
    try {
        const fs::path work = fs::weakly_canonical(testWorkRoot(argv[0]));
        const fs::path folder =
            fs::weakly_canonical(argc > 1 ? fs::u8path(argv[1]) : work / "pipeline");
        fs::create_directories(folder);
        if (argc > 2 && std::string(argv[2]) == "--music-inset-only") {
            checkMusicInsetRouting(folder);
            std::cout << "Miniature-score routing and explicit music override checks passed.\n";
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "--crop-algorithm-projects") {
            checkLayerContentCrops(folder);
            checkProjectCropAlgorithm(folder);
            std::cout << "Cropping algorithm projects written.\n";
            return 0;
        }
        checkRenderCacheControlIdentity();
        checkOrnamentalTitleGeometry();
        checkBookOutlineOnDesk();
        checkCompactGuideGeometry();
        checkTypeAroundMusic();
        checkStavesLeavingThePhotograph();
        checkMixedSpreadRetry(folder);
        if (argc > 2 && std::string(argv[2]) == "--mixed-spread-only") {
            std::cout << "Mixed-content, blank-facing and per-page retry checks passed.\n";
            return 0;
        }
        checkMusicInsetRouting(folder);
        checkCropBackgrounds(folder);
        checkContentBoxCrops(folder);
        checkCustomCropSize(folder);
        checkPassthroughCustomCrop(folder);
        checkExportResolution(folder);
        checkCachedContentMeasurement(folder);
        checkKeptPlans(folder);
        checkCropModel(folder);
        checkLayerContentCrops(folder);
        checkProjectCropAlgorithm(folder);
        checkTiffThumbnails(folder);
        checkThumbnailRecoveryName(folder);
        checkProjectRecovery(folder);
        checkProjectValidationCache(folder);
        checkProjectCompression(folder);
        checkNegativeCropMargins(folder);
        for (const char *release : {"alpha3", "alpha4"})
            checkEarlierReleaseFiles(folder, release);
        checkMissingSources(folder);
        const auto source = folder / fs::u8path("input-é-音楽.tif");
        cv::Mat image(1000, 700, CV_8UC3, cv::Scalar::all(242));
        cv::rectangle(image, {65, 65}, {635, 935}, cv::Scalar::all(30), 2);
        cv::rectangle(image, {75, 75}, {625, 925}, cv::Scalar::all(30), 2);
        for (int row = 0; row < 9; ++row)
            cv::putText(image, "DOCUMENT TEXT " + std::to_string(row), {115, 150 + row * 80},
                        cv::FONT_HERSHEY_SIMPLEX, .7, cv::Scalar::all(25), 2, cv::LINE_AA);
        writeTiff(source, image, {});
        AnalysisOptions analysis;
        analysis.music = false;
        analysis.crinkled = false;
        auto document = openDocument(source, analysis);
        require(document.pages.size() == 1, "document page count");
        checkGuideResets(document);
        const auto original_control_count = document.pages[0].controls.size();
        require(original_control_count > 9,
                "default controls must use diagnostic document observations");
        RenderOptions render;
        render.width = 700;
        const auto original_preview = renderPreview(document, 0, render, {700, 1000});
        require(original_preview.bgr.size() == original_preview.canvas.size,
                "preview coordinate canvas size");
        auto uncapped = renderPreview(document, 0, render, {4000, 4000});
        for (int turns = 1; turns < 4; ++turns) {
            auto rotated_options = render;
            rotated_options.quarter_turns = turns;
            auto rotated = renderPreview(document, 0, rotated_options, {4000, 4000});
            cv::Mat expected;
            cv::rotate(uncapped.bgr, expected,
                       turns == 1   ? cv::ROTATE_90_COUNTERCLOCKWISE
                       : turns == 2 ? cv::ROTATE_180
                                    : cv::ROTATE_90_CLOCKWISE);
            require(rotated.bgr.size() == expected.size() &&
                        cv::norm(rotated.bgr, expected, cv::NORM_INF) <= 1,
                    "output quarter turns must preserve corrected sampling: turn=" +
                        std::to_string(turns) + " size=" + std::to_string(rotated.bgr.cols) + "x" +
                        std::to_string(rotated.bgr.rows) +
                        " expected=" + std::to_string(expected.cols) + "x" +
                        std::to_string(expected.rows) + " delta=" +
                        std::to_string(rotated.bgr.size() == expected.size()
                                           ? cv::norm(rotated.bgr, expected, cv::NORM_INF)
                                           : -1));
            require(rotated.canvas.unrotated_size == uncapped.canvas.size,
                    "rotated preview must retain unrotated coordinate dimensions");
        }
        auto no_controls = document;
        setControlPoints(no_controls, 0, {});
        const auto no_control_preview = renderPreview(no_controls, 0, render, {700, 1000});
        require(cv::norm(original_preview.bgr, no_control_preview.bgr, cv::NORM_INF) == 0,
                "identity editing controls change automatic pixels");
        const auto automatic_model = document.pages[0].model;
        const auto bounds = automatic_model.music_bounds;
        const cv::Point2d center((bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2);
        const auto middle_iterator =
            std::min_element(document.pages[0].controls.begin(), document.pages[0].controls.end(),
                             [&](const auto &a, const auto &b) {
                                 return cv::norm(a.anchor - center) < cv::norm(b.anchor - center);
                             });
        const auto middle_index =
            static_cast<std::size_t>(middle_iterator - document.pages[0].controls.begin());
        const auto middle = *middle_iterator;
        const auto source_anchor = pageToSource(document, 0, middle.anchor);
        const cv::Point2d desired = middle.position + cv::Point2d((bounds[2] - bounds[0]) * .008,
                                                                  (bounds[3] - bounds[1]) * -.006);
        moveControlPoint(document, 0, middle.id, desired);
        require(cv::norm(sourceToPage(document, 0, source_anchor) - desired) < 1e-7,
                "shared map does not satisfy dragged control");
        require(document.pages[0].model.focal == automatic_model.focal &&
                    document.pages[0].model.curvature == automatic_model.curvature,
                "manual edits changed automatic fitted geometry");
        const auto changed = renderPreview(document, 0, render, {700, 1000});
        require(changed.bgr.size() != original_preview.bgr.size() ||
                    cv::norm(changed.bgr, original_preview.bgr, cv::NORM_INF) > 0,
                "control drag did not change rendered pixels");
        const auto accepted = document.pages[0].controls;
        for (std::size_t i = 0; i < accepted.size();
             i += std::max<std::size_t>(1, accepted.size() / 20)) {
            const auto &control = accepted[i];
            const auto source_pixel =
                automatic_model.forward(control.anchor) / document.analysis_scale;
            require(cv::norm(pageToSource(document, 0, control.position) - source_pixel) < .05,
                    "passive observed control left its actual source ink");
        }
        bool rejected = false;
        try {
            moveControlPoint(document, 0, middle.id, document.pages[0].controls.front().position);
        } catch (const std::exception &) {
            rejected = true;
        }
        require(rejected && document.pages[0].controls.at(middle_index).position ==
                                accepted.at(middle_index).position,
                "invalid edit was not rejected transactionally");
        rejected = false;
        try {
            moveControlPoint(document, 0, middle.id, {bounds[2] + .4, middle.anchor.y + .03});
        } catch (const std::exception &) {
            rejected = true;
        }
        require(rejected, "a noncoincident folding edit was accepted");
        const auto added = addControlPoint(document, 0, desired + cv::Point2d(.09, .08));
        require(document.pages[0].controls.size() == original_control_count + 1, "add control");
        removeControlPoint(document, 0, added);
        require(document.pages[0].controls.size() == original_control_count, "remove control");
        const auto canvas = planCanvas(document, 0, render);
        for (int i = 0; i <= 100; ++i)
            for (auto pixel : {cv::Point2d((image.cols - 1) * i / 100., 0),
                               cv::Point2d((image.cols - 1) * i / 100., image.rows - 1.),
                               cv::Point2d(0, (image.rows - 1) * i / 100.),
                               cv::Point2d(image.cols - 1., (image.rows - 1) * i / 100.)}) {
                const auto flat = sourceToPage(document, 0, pixel);
                require(cv::norm(pageToSource(document, 0, flat) - pixel) < .05,
                        "edit source-frame roundtrip");
                const auto p = flat - canvas.origin;
                require(p.x * canvas.ppu >= -1 && p.x * canvas.ppu <= canvas.size.width &&
                            p.y * canvas.yppu >= -1 && p.y * canvas.yppu <= canvas.size.height,
                        "manual edit clipped the original frame");
            }
        const auto corrected = folder / "edited.tif";
        exportDocument(document, corrected, render, folder / "diagnostics");
        auto *tiff = TIFFOpen(corrected.string().c_str(), "r");
        require(tiff != nullptr, "open exported TIFF");
        uint16_t compression = 0;
        TIFFGetField(tiff, TIFFTAG_COMPRESSION, &compression);
        TIFFClose(tiff);
        require(compression == COMPRESSION_LZW, "manual export is not TIFF LZW");
        const auto output = readImage(corrected).bgr;
        cv::Mat map_x(10, 10, CV_32F), map_y(10, 10, CV_32F), sampled;
        for (int y = 0; y < 10; ++y)
            for (int x = 0; x < 10; ++x) {
                const int px = (output.cols - 1) * x / 9, py = (output.rows - 1) * y / 9;
                const auto source_pixel = pageToSource(
                    document, 0, canvas.origin + cv::Point2d(px / canvas.ppu, py / canvas.yppu));
                map_x.at<float>(y, x) = static_cast<float>(source_pixel.x);
                map_y.at<float>(y, x) = static_cast<float>(source_pixel.y);
            }
        cv::remap(document.image.bgr, sampled, map_x, map_y, cv::INTER_CUBIC, cv::BORDER_CONSTANT,
                  cv::Scalar::all(255));
        for (int y = 0; y < 10; ++y)
            for (int x = 0; x < 10; ++x)
                require(
                    sampled.at<cv::Vec3b>(y, x) ==
                        output.at<cv::Vec3b>((output.rows - 1) * y / 9, (output.cols - 1) * x / 9),
                    "edited export differs from one original-image resample");
        const std::array<double, 4> crop = {bounds[0] + .1, bounds[1] + .1, bounds[2] - .1,
                                            bounds[3] - .1};
        setCustomCrop(document, 0, crop);
        auto crop_options = render;
        crop_options.crop = "tight";
        crop_options.scale = 1.5;
        crop_options.height = 1.2;
        const auto crop_without_margin = planCanvas(document, 0, crop_options);
        crop_options.extra_crop_margin = 23;
        const auto cropped = planCanvas(document, 0, crop_options);
        require(cropped.size == crop_without_margin.size + cv::Size(46, 46) &&
                    cropped.crop.at("mode") == "manual" && cropped.ppu == crop_without_margin.ppu &&
                    cropped.yppu == crop_without_margin.yppu,
                "custom crop margin changed its pixel density or dimensions incorrectly");
        require(cv::norm(cropped.origin - crop_without_margin.origin +
                         cv::Point2d(23. / cropped.ppu, 23. / cropped.yppu)) < 1e-12,
                "custom crop margin did not expand its origin in final output pixels");
        {
            auto fitted = document;
            auto &floor = fitted.pages[0].model.sampling_floor;
            floor = 1.1 * cropped.conservative_ppu * fitted.analysis_scale;
            require(planCanvas(fitted, 0, crop_options).ppu == cropped.ppu,
                    "a fold overrode the chosen export width");
            auto automatic = crop_options;
            automatic.width.reset();
            const auto kept = planCanvas(fitted, 0, automatic);
            require(std::abs(kept.ppu / planCanvas(document, 0, automatic).ppu - 1.1) < 1e-8,
                    "a fold changed the sampling density of the whole page");
            auto &model = fitted.pages[0].model;
            model.height_bounds = model.music_bounds;
            model.height_grid = cv::Mat::zeros(96, 144, CV_64F);
            model.offset_grid = cv::Mat::zeros(96, 144, CV_64FC2);
            model.height_grid.at<double>(94, 142) = .0001;
            model.offset_grid.at<cv::Vec2d>(95, 143) = {.0002, -.0001};
            model.rebuild();
            const auto path = folder / "fold.dewarp";
            saveSession(path, fitted, crop_options);
            const auto reopened = loadSession(path);
            const auto &saved = reopened.pages[0].model;
            require(saved.sampling_floor == floor,
                    "session lost the sampling density before flattening the fold");
            require(saved.height_bounds == model.height_bounds &&
                        cv::norm(model.height_grid, saved.height_grid, cv::NORM_INF) == 0 &&
                        cv::norm(model.offset_grid, saved.offset_grid, cv::NORM_INF) == 0,
                    "session changed the fitted page surface");
        }
        const auto session = folder / fs::u8path("session-é-音楽.dewarp");
        saveSession(session, document, crop_options);
        require(fs::file_size(session) < 1024 * 1024,
                "session unexpectedly contains raster-sized data");
        RenderOptions restored_options;
        const auto restored = loadSession(session, &restored_options);
        require(restored_options.extra_crop_margin == 23, "session lost extra crop margin");
        const auto preview_before = renderPreview(document, 0, crop_options, {700, 1000});
        const auto preview_after = renderPreview(restored, 0, restored_options, {700, 1000});
        require(preview_before.bgr.size() == preview_after.bgr.size() &&
                    cv::norm(preview_before.bgr, preview_after.bgr, cv::NORM_INF) == 0,
                "session did not restore exact edited preview pixels");
        require(restored.pages[0].custom_crop == document.pages[0].custom_crop,
                "session lost custom crop");
        {
            auto cropped = restored;
            const auto framed = planCanvas(cropped, 0, {});
            const cv::Point2d middle((crop[0] + crop[2]) / 2, (crop[1] + crop[3]) / 2);
            const auto middle_source = pageToSource(cropped, 0, middle);
            const auto keepsCrop = [&](const char *operation) {
                const auto &bounds = cropped.pages[0].custom_crop;
                const auto canvas = planCanvas(cropped, 0, {});
                const auto inside = sourceToPage(cropped, 0, middle_source);
                require(bounds && inside.x > (*bounds)[0] && inside.x < (*bounds)[2] &&
                            inside.y > (*bounds)[1] && inside.y < (*bounds)[3] &&
                            canvas.size.width > .8 * framed.size.width &&
                            canvas.size.width < 1.5 * framed.size.width &&
                            canvas.size.height > .8 * framed.size.height &&
                            canvas.size.height < 1.5 * framed.size.height,
                        std::string(operation) + " lost the custom crop's content");
            };
            clearControlPoints(cropped, 0);
            keepsCrop("clearing the control points");
            resetControlPoints(cropped, 0);
            keepsCrop("resetting the control points");
            exportDocument(cropped, folder / "crop-after-reset.tif", {});
        }
        setCustomCrop(document, 0, std::nullopt);
        require(planCanvas(document, 0, render).crop.is_null(), "clear custom crop");
        resetControlPoints(document, 0);
        require(cv::norm(renderPreview(document, 0, render, {700, 1000}).bgr, original_preview.bgr,
                         cv::NORM_INF) == 0,
                "reset did not restore automatic image");
        auto sparse_reference = document;
        auto &reference_bounds = sparse_reference.pages[0].model.music_bounds;
        reference_bounds[3] =
            reference_bounds[1] + (reference_bounds[3] - reference_bounds[1]) * .02;
        const auto sparse_diagnostics = folder / "sparse-reference-diagnostics";
        exportDocument(sparse_reference, folder / "sparse-reference.tif", render,
                       sparse_diagnostics);
        std::ifstream sparse_detail_file(
            sparse_diagnostics / fs::u8path(sparse_reference.source_path.filename().u8string() +
                                            ".document-detail.png"),
            std::ios::binary);
        const std::vector<unsigned char> sparse_detail_bytes(
            (std::istreambuf_iterator<char>(sparse_detail_file)), std::istreambuf_iterator<char>());
        const auto sparse_detail = cv::imdecode(sparse_detail_bytes, cv::IMREAD_COLOR);
        require(!sparse_detail.empty() && sparse_detail.rows > sparse_detail.cols,
                "document diagnostics hid the page below a sparse text reference");
        auto legacy_data = readProjectJson(session);
        legacy_data["version"] = 1;
        legacy_data["source"].erase("frame");
        legacy_data["source"].erase("frame_count");
        const auto legacy_session = folder / "legacy-version-1.dewarp";
        std::ofstream(legacy_session) << legacy_data.dump(2);
        const auto legacy_project = loadProject(legacy_session);
        require(legacy_project.images.size() == 1 &&
                    legacy_project.current().document->pages[0].custom_crop ==
                        restored.pages[0].custom_crop,
                "legacy single-image session did not open as a project");
        const auto second_source = folder / fs::u8path("second-é-音楽.tif");
        fs::copy_file(source, second_source, fs::copy_options::overwrite_existing);
        auto second = document;
        second.source_path = second_source;
        Project project;
        project.images.push_back({std::make_shared<Document>(restored), restored_options, 0});
        auto second_options = render;
        second_options.height = .8;
        second_options.width = 815;
        second_options.crop = "content";
        second_options.extra_crop_margin = 17;
        project.images.push_back({std::make_shared<Document>(second), second_options, 0});
        project.active_image = 1;
        project.output_directory = fs::absolute(folder / fs::u8path("exports-音楽"));
        project.diagnostics_directory = fs::absolute(folder / "project-diagnostics");
        project.gui_state = {
            {"drafts",
             json::array({{{"image", 0}, {"page", 0}, {"width", "1800"}, {"music", 2}}})}};
        const auto project_file = folder / fs::u8path("multi-é-音楽.dewarp");
        saveProject(project_file, project);
        const auto reopened_project = loadProject(project_file);
        require(reopened_project.images.size() == 2 && reopened_project.active_image == 1,
                "multi-image project selection was lost");
        {
            auto saved = readProjectJson(project_file);
            require(saved.value("created_with", "") == releaseVersion() &&
                        saved.value("last_saved_with", "") == releaseVersion() &&
                        reopened_project.created_with == releaseVersion(),
                    "a new project did not record the release that saved it");
            auto older = reopened_project;
            older.created_with = "alpha2";
            saveProject(project_file, older);
            saved = readProjectJson(project_file);
            require(saved.value("created_with", "") == "alpha2" &&
                        saved.value("last_saved_with", "") == releaseVersion() &&
                        loadProject(project_file).created_with == "alpha2",
                    "saving a project changed the release that created it");
            saved.erase("created_with");
            saved.erase("last_saved_with");
            std::ofstream(project_file) << saved.dump(2);
            require(loadProject(project_file).created_with == "before alpha4",
                    "a project from before alpha4 claimed a creating release");
            saveProject(project_file, project);
        }
        require(reopened_project.gui_state == project.gui_state,
                "GUI settings drafts were lost on project save/reopen");
        require(reopened_project.output_directory == project.output_directory &&
                    reopened_project.diagnostics_directory == project.diagnostics_directory,
                "project output directories were lost");
        for (std::size_t i = 0; i < project.images.size(); ++i) {
            const auto &before = project.images[i];
            const auto &after = reopened_project.images[i];
            require(before.rendering.width == after.rendering.width &&
                        before.rendering.height == after.rendering.height &&
                        before.rendering.crop == after.rendering.crop &&
                        before.rendering.extra_crop_margin == after.rendering.extra_crop_margin &&
                        before.document->pages[0].custom_crop ==
                            after.document->pages[0].custom_crop,
                    "per-image project settings or crop were lost");
            const auto a =
                renderPreview(*before.document, before.page, before.rendering, {700, 1000});
            const auto b = renderPreview(*after.document, after.page, after.rendering, {700, 1000});
            require(a.bgr.size() == b.bgr.size() && cv::norm(a.bgr, b.bgr, cv::NORM_INF) == 0,
                    "multi-image project preview was not restored exactly");
        }
        const auto retried = reanalyzeDocument(restored, analysis);
        require(!retried.pages[0].custom_crop &&
                    retried.pages[0].controls.size() == original_control_count &&
                    retried.pages[0].controls[4].anchor == retried.pages[0].controls[4].position,
                "reanalyzing did not reset manual controls and crop");
        const auto music_source = work / "synthetic/convex_indented/input.tif";
        require(
            fs::exists(music_source),
            "generate physical fixtures (tests/make_physical_fixtures.py) before pipeline check");
        AnalysisOptions music_analysis;
        music_analysis.music = true;
        music_analysis.crinkled = false;
        auto music_document = openDocument(music_source, music_analysis);
        std::size_t expected_staff_points = 0;
        for (const auto &staff : music_document.pages[0].staves)
            for (const auto &row : staff.y)
                for (double y : row)
                    expected_staff_points += std::isfinite(y);
        require(music_document.pages[0].controls.size() == expected_staff_points + 4 &&
                    expected_staff_points > 256,
                "music handles do not match every diagnostic staff point");
        checkMusicCornerHandles(music_document, folder);
        checkMusicSideBend(music_document);
        checkClearedCorner(work);
        checkDiagnosticCropFallback(music_document, folder);
        checkBeyondTheHorizon(music_document);
        checkLightProjects(work, folder);
        const auto &music_controls = music_document.pages[0].controls;
        const auto music_handle = music_controls.at(music_controls.size() / 2);
        moveControlPoint(music_document, 0, music_handle.id,
                         music_handle.anchor + cv::Point2d(.002, -.002));
        require(std::count_if(music_document.pages[0].controls.begin(),
                              music_document.pages[0].controls.end(),
                              [](const auto &control) { return control.edited; }) == 1,
                "passive observed handles became explicit user constraints");
        const auto music_preview = renderPreview(music_document, 0, render, {700, 1000});
        require(!music_preview.bgr.empty(), "dense observed-control preview failed");
        const auto facing_source = work / "facing/both_full/input.tif";
        require(fs::exists(facing_source),
                "generate facing fixtures (tests/make_facing_fixtures.py) before pipeline check");
        const auto stack_source = folder / "multi-page-source.tif";
        const cv::Mat first_frame(80, 120, CV_8UC3, cv::Scalar(230, 80, 15));
        const auto second_frame = readImage(facing_source).bgr;
        writeMultiPageFixture(stack_source, {first_frame, second_frame});
        require(inspectSource(stack_source).frame_count == 2,
                "multi-page TIFF frame enumeration failed");
        bool invalid_frame = false;
        try {
            (void)readImage(stack_source, 2);
        } catch (const std::exception &) {
            invalid_frame = true;
        }
        require(invalid_frame, "out-of-range TIFF frame was silently read as a different page");
        const auto first_document = openDocument(stack_source, analysis, {}, 0);
        require(first_document.source_frame == 0 && first_document.source_frame_count == 2 &&
                    cv::norm(first_document.image.bgr, first_frame, cv::NORM_INF) == 0,
                "first TIFF source frame changed");
        ProjectImage disabled_passthrough(std::make_shared<Document>(first_document));
        require(first_document.assessment.value("action", "") == "passthrough",
                "blank fixture must exercise direct passthrough");
        disabled_passthrough.setPageEnabled(0, false);
        require(
            exportProjectImage(disabled_passthrough, folder / "disabled-passthrough.tif").empty() &&
                !fs::exists(folder / "disabled-passthrough.tif"),
            "direct passthrough bypassed the disabled-page setting");
        auto facing_analysis = music_analysis;
        facing_analysis.page_count = 2;
        ProjectImage spread(
            std::make_shared<Document>(openDocument(stack_source, facing_analysis, {}, 1)));
        require(spread.document->source_frame == 1 && spread.document->source_frame_count == 2 &&
                    cv::norm(spread.document->image.bgr, second_frame, cv::NORM_INF) == 0,
                "second TIFF source frame changed");
        require(spread.document->pages.size() == 2, "project spread needs two pages");
        for (std::size_t side = 0; side < 2; ++side) {
            const auto &diagnostics = spread.document->pages[side].model.diagnostics;
            require(diagnostics.value("spread_division", "") == "staff_families" &&
                        diagnostics.value("page_side", "") == (side == 0 ? "left" : "right") &&
                        diagnostics.contains("source_region"),
                    "a spread of two families of staves did not record its pages' regions");
        }
        const auto &left_region = spread.document->pages[0].model.diagnostics.at("source_region");
        const auto &right_region = spread.document->pages[1].model.diagnostics.at("source_region");
        const double division = left_region.at(2).get<double>(),
                     spread_width = analysisSize(*spread.document).width;
        require(division == right_region.at(0).get<double>() &&
                    std::abs(division - spread_width / 2.) < .01 * spread_width,
                "a spread of two families of staves was not divided in the gap between them (at " +
                    std::to_string(division) + ")");
        spread.renderOptions(0).width = 320;
        spread.renderOptions(1).width = 400;
        spread.renderOptions(1).scale = 1.5;
        spread.renderOptions(1).height = 1.2;
        const auto right_bounds = spread.document->pages[1].model.music_bounds;
        setCustomCrop(*spread.document, 1, right_bounds);
        const auto right_preview = renderPreview(*spread.document, 1, spread.renderOptions(1));
        const auto right_model = spread.document->pages[1].model;
        const auto right_staves = spread.document->pages[1].staves;
        auto smaller_analysis = spread.analysisOptions(0);
        smaller_analysis.analysis_size = 2048;
        spread.setPageEnabled(0, false);
        reanalyzeProjectPage(spread, 0, smaller_analysis);
        require(!spread.pageEnabled(0) && spread.pageEnabled(1),
                "reanalysis changed per-page enabled settings");
        require(spread.analysisOptions(0).analysis_size == 2048 &&
                    spread.analysisOptions(1).analysis_size == AnalysisOptions{}.analysis_size,
                "per-page analysis sizes were not independent");
        require(spread.document->pages[1].model.focal == right_model.focal &&
                    spread.document->pages[1].staves[0].y == right_staves[0].y &&
                    spread.document->pages[1].custom_crop == right_bounds,
                "reanalyzing left page modified the right page");
        const auto right_after = renderPreview(*spread.document, 1, spread.renderOptions(1));
        require(right_after.bgr.size() == right_preview.bgr.size() &&
                    cv::norm(right_after.bgr, right_preview.bgr, cv::NORM_INF) == 0,
                "reanalyzing left page changed right preview pixels");
        const auto independent_fit = reanalyzeDocument(*spread.document, smaller_analysis);
        double coordinate_error = 0;
        for (const auto &control : independent_fit.pages[0].controls) {
            const auto expected = independent_fit.pages[0].model.forward(control.anchor) /
                                  independent_fit.analysis_scale;
            const auto actual = pageToSource(*spread.document, 0, control.anchor);
            coordinate_error = std::max(coordinate_error, cv::norm(expected - actual));
        }
        require(coordinate_error < 1e-7,
                "per-page analysis normalization changed the physical source projection");
        const auto left_bounds = spread.document->pages[0].model.music_bounds;
        setCustomCrop(*spread.document, 0, left_bounds);
        const auto observed =
            spread.document->pages[0].controls.at(spread.document->pages[0].controls.size() / 2);
        moveControlPoint(*spread.document, 0, observed.id,
                         observed.position + cv::Point2d(.001, 0));
        const auto left_preview = renderPreview(*spread.document, 0, spread.renderOptions(0));
        spread.page = 1;
        switchImagePageMode(spread, 1);
        require(spread.document->pages.size() == 1, "switch to single-page mode");
        require(spread.pageEnabled(0), "a new page mode must start enabled");
        spread.setPageEnabled(0, false);
        spread.renderOptions(0).width = 277;
        setCustomCrop(*spread.document, 0, spread.document->pages[0].model.music_bounds);
        const auto single_preview = renderPreview(*spread.document, 0, spread.renderOptions(0));
        Project cached_project;
        cached_project.images.push_back(spread);
        cached_project.images.emplace_back(std::make_shared<Document>(first_document));
        const auto cached_file = folder / "cached-modes.dewarp";
        saveProject(cached_file, cached_project);
        auto cached_reopened = loadProject(cached_file);
        auto &cached_image = cached_reopened.current();
        require(cached_reopened.images.size() == 2 && cached_image.document->source_frame == 1 &&
                    cached_reopened.images[1].document->source_frame == 0 &&
                    cached_reopened.images[1].document->source_frame_count == 2 &&
                    cv::norm(sourceImage(*cached_reopened.images[1].document).bgr, first_frame,
                             cv::NORM_INF) == 0,
                "project did not preserve distinct frames from the same TIFF");
        require(cached_image.two_page && cached_image.document->pixel_store &&
                    cached_image.two_page->document->pixel_store ==
                        cached_image.document->pixel_store,
                "cached modes did not share the source pixels");
        require(!cached_image.pageEnabled(0), "disabled active page lost on save/reopen");
        const PipelineCallbacks must_restore{
            {[](const Message &) {
                throw std::runtime_error("cached mode unexpectedly reran image analysis");
            }},
            {}};
        switchImagePageMode(cached_image, 2, must_restore);
        require(!cached_image.pageEnabled(0) && cached_image.pageEnabled(1),
                "cached two-page enable settings lost on save/reopen");
        require(cached_image.page == 1 && cached_image.document->pages.size() == 2 &&
                    cached_image.renderOptions(0).width == 320 &&
                    cached_image.renderOptions(1).scale == 1.5 &&
                    cached_image.analysisOptions(0).analysis_size == 2048 &&
                    cached_image.analysisOptions(1).analysis_size ==
                        AnalysisOptions{}.analysis_size,
                "cached two-page settings/selection lost on project reopen");
        const auto left_restored =
            renderPreview(*cached_image.document, 0, cached_image.renderOptions(0));
        const auto right_restored =
            renderPreview(*cached_image.document, 1, cached_image.renderOptions(1));
        require(cv::norm(left_restored.bgr, left_preview.bgr, cv::NORM_INF) == 0 &&
                    cv::norm(right_restored.bgr, right_preview.bgr, cv::NORM_INF) == 0,
                "cached two-page geometry/controls/crops did not restore exact pixels");
        const auto right_only = exportProjectImage(cached_image, folder / "enabled-right.tif",
                                                   folder / "enabled-right-diagnostics");
        require(right_only.size() == 1 && right_only.front().side == "right" &&
                    right_only.front().output.filename() == "enabled-right_b.tif" &&
                    !fs::exists(folder / "enabled-right_a.tif"),
                "disabled A exported, or enabled B lost its original suffix");
        const auto right_report = json::parse(std::ifstream(
            folder / "enabled-right-diagnostics" /
            fs::u8path(cached_image.document->source_path.filename().u8string() + ".report.json")));
        require(right_report.at("outputs").size() == 1 &&
                    right_report.at("pages").at(0).at("side") == "right" &&
                    !fs::exists(folder / "enabled-right-diagnostics/a"),
                "disabled A produced diagnostic output");
        const auto disabled_snapshot = cached_image;
        cached_image.setPageEnabled(0, true);
        require(!disabled_snapshot.pageEnabled(0),
                "changing enabled state mutated an undo snapshot");
        const auto exported =
            exportProjectImage(cached_image, folder / "spread.tif", folder / "spread-diagnostics");
        require(exported.size() == 2 && exported[0].output.filename() == "spread_a.tif" &&
                    exported[1].output.filename() == "spread_b.tif" &&
                    exported[0].size.width == 320 && exported[1].size.width == 600,
                "per-page export ignored separate scale/width settings");
        for (const auto &page : exported) {
            auto tiff = TIFFOpen(page.output.string().c_str(), "r");
            uint16_t compression = 0;
            require(tiff, "per-page TIFF export missing");
            TIFFGetField(tiff, TIFFTAG_COMPRESSION, &compression);
            TIFFClose(tiff);
            require(compression == COMPRESSION_LZW, "per-page export is not LZW TIFF");
        }
        {
            BatchProject exporting;
            exporting.images.push_back(cached_image);
            ExportNames names(exporting, true);
            ExportOutcome outcome;
            fs::remove_all(folder / "staged-spread-diagnostics");
            const auto published = exportWithRecovery(
                cached_image, folder / "staged-spread.tif", folder / "staged-spread-diagnostics",
                folder / "staged-spread.original.tif", true, {}, names, outcome);
            require(published.size() == 2, "the staged spread was not exported");
            for (const auto page : {"page-1", "page-2"}) {
                const auto report = json::parse(std::ifstream(
                    folder / "staged-spread-diagnostics" / page /
                    fs::u8path(cached_image.document->source_path.filename().u8string() +
                               ".report.json")));
                std::vector<std::string> named;
                for (const auto &output : report.at("outputs"))
                    named.push_back(output.get<std::string>());
                for (const auto &entry : report.at("pages"))
                    named.push_back(entry.at("output").get<std::string>());
                require(!named.empty(), "a staged page's report names no output");
                for (const auto &name : named)
                    require(fs::u8path(name).parent_path() == folder &&
                                fs::exists(fs::u8path(name)),
                            "a staged page's report names " + name + ", not the file published");
            }
        }
        cached_image.setPageEnabled(1, false);
        const auto left_only = exportProjectImage(cached_image, folder / "enabled-left.tif");
        require(left_only.size() == 1 && left_only.front().side == "left" &&
                    left_only.front().output.filename() == "enabled-left_a.tif" &&
                    !fs::exists(folder / "enabled-left_b.tif"),
                "disabled B exported, or enabled A lost its original suffix");
        cached_image.setPageEnabled(0, false);
        require(exportProjectImage(cached_image, folder / "disabled-spread.tif",
                                   folder / "disabled-spread-diagnostics")
                        .empty() &&
                    !fs::exists(folder / "disabled-spread_a.tif") &&
                    !fs::exists(folder / "disabled-spread_b.tif") &&
                    !fs::exists(folder / "disabled-spread-diagnostics"),
                "an entirely disabled spread produced output");
        switchImagePageMode(cached_image, 1, must_restore);
        require(!cached_image.pageEnabled(0), "cached single-page disable setting was lost");
        require(exportProjectImage(cached_image, folder / "disabled-single.tif").empty() &&
                    !fs::exists(folder / "disabled-single.tif"),
                "a disabled single page produced output");
        const auto single_restored =
            renderPreview(*cached_image.document, 0, cached_image.renderOptions(0));
        require(cached_image.renderOptions(0).width == 277 &&
                    cv::norm(single_restored.bgr, single_preview.bgr, cv::NORM_INF) == 0,
                "cached single-page state did not survive a round trip");
        auto malformed_enabled = readProjectJson(cached_file);
        const auto malformed_enabled_file = folder / "malformed-page-enabled.dewarper";
        const auto waits_again = [&] {
            std::ofstream(malformed_enabled_file) << malformed_enabled.dump(2);
            const auto loaded = loadProject(malformed_enabled_file);
            const auto &waiting = loaded.gui_state.at("pending_images");
            return loaded.images.size() == 1 && loaded.images[0].document->source_frame == 0 &&
                   loaded.load_warnings.size() == 1 && waiting.size() == 1 &&
                   waiting[0].at("frame") == 1 && waiting[0].at("enabled") == true;
        };
        malformed_enabled["images"][0]["page_enabled"] = json::array({true, false});
        require(waits_again(), "invalid saved enabled-vector length was accepted");
        malformed_enabled["images"][0]["page_enabled"] = json::array({0});
        require(waits_again(), "non-boolean saved enabled setting was accepted");
        auto legacy_enabled = readProjectJson(cached_file);
        for (auto &entry : legacy_enabled["images"]) {
            entry.erase("page_enabled");
            for (auto &mode : entry["modes"])
                if (mode.is_object())
                    mode.erase("page_enabled");
        }
        const auto legacy_enabled_file = folder / "legacy-page-enabled.dewarper";
        std::ofstream(legacy_enabled_file) << legacy_enabled.dump(2);
        auto legacy_enabled_project = loadProject(legacy_enabled_file);
        require(legacy_enabled_project.current().pageEnabled(0),
                "old projects must default to enabled");
        switchImagePageMode(legacy_enabled_project.current(), 2, must_restore);
        require(legacy_enabled_project.current().pageEnabled(0) &&
                    legacy_enabled_project.current().pageEnabled(1),
                "old cached modes must default to enabled");
        Project empty_project;
        const auto empty_project_file = folder / "empty.dewarper";
        saveProject(empty_project_file, empty_project);
        const auto empty_reopened = loadProject(empty_project_file);
        require(empty_reopened.images.empty() && empty_reopened.active_image == 0,
                "empty project did not round trip");
        Project pending_project;
        pending_project.gui_state = {
            {"pending_images", json::array({{{"source", stack_source.generic_u8string()},
                                             {"frame", 1},
                                             {"frame_count", 2},
                                             {"inspected", true}}})}};
        const auto pending_file = folder / "pending-only.dewarp";
        saveProject(pending_file, pending_project);
        const auto pending_reopened = loadProject(pending_file);
        require(pending_reopened.images.empty() && pending_reopened.active_image == 0 &&
                    pending_reopened.gui_state == pending_project.gui_state,
                "pending imports were lost when saving a project with no completed images");

        const auto original_size = fs::file_size(stack_source);
        const auto original_time = fs::last_write_time(stack_source);
        std::uint64_t pixel_byte = 0;
        {
            std::unique_ptr<TIFF, decltype(&TIFFClose)> tiff(
                TIFFOpen(stack_source.string().c_str(), "r"), TIFFClose);
            uint64_t *offsets = nullptr, *counts = nullptr;
            require(tiff && TIFFSetDirectory(tiff.get(), 0) &&
                        TIFFGetField(tiff.get(), TIFFTAG_STRIPOFFSETS, &offsets) &&
                        TIFFGetField(tiff.get(), TIFFTAG_STRIPBYTECOUNTS, &counts),
                    "cannot find the first TIFF frame's pixels");
            pixel_byte = offsets[0] + counts[0] / 2;
        }
        char pixel_value = 0;
        {
            std::fstream file(stack_source, std::ios::in | std::ios::out | std::ios::binary);
            file.seekg(static_cast<std::streamoff>(pixel_byte));
            file.get(pixel_value);
            file.seekp(static_cast<std::streamoff>(pixel_byte));
            file.put(static_cast<char>(pixel_value ^ 0x5a));
        }
        fs::last_write_time(stack_source, original_time);
        require(fs::file_size(stack_source) == original_size,
                "the pixel edit fixture changed the file's length");
        bool changed_source_rejected = false;
        {
            const auto reopened = loadProject(cached_file);
            require(reopened.images[0].document->source_frame == 1 &&
                        cv::norm(sourceImage(*reopened.images[0].document).bgr, second_frame,
                                 cv::NORM_INF) == 0,
                    "a frame whose pixels were kept was not decoded");
            try {
                (void)sourceImage(*reopened.images[1].document);
            } catch (const std::runtime_error &error) {
                changed_source_rejected =
                    std::string(error.what()).find("changed") != std::string::npos;
            }
        }
        {
            std::fstream file(stack_source, std::ios::in | std::ios::out | std::ios::binary);
            file.seekp(static_cast<std::streamoff>(pixel_byte));
            file.put(pixel_value);
        }
        fs::last_write_time(stack_source, original_time);
        require(changed_source_rejected, "a changed source was decoded without notice");

        {
            const auto reopened = loadProject(cached_file);
            {
                std::ofstream file(stack_source, std::ios::binary | std::ios::app);
                file.put('x');
            }
            for (const auto &image : reopened.images)
                (void)sourceImage(*image.document);
        }
        fs::resize_file(stack_source, original_size);
        bool changed_after_open = true;
        {
            const auto reopened = loadProject(cached_file);
            auto first_changed = first_frame.clone(), second_changed = second_frame.clone();
            for (auto *frame : {&first_changed, &second_changed})
                cv::rectangle(*frame, {4, 4}, {24, 24}, cv::Scalar::all(0), cv::FILLED);
            writeMultiPageFixture(stack_source, {first_changed, second_changed});
            for (const auto &image : reopened.images) {
                bool rejected = false;
                try {
                    (void)sourceImage(*image.document);
                } catch (const std::runtime_error &error) {
                    rejected = std::string(error.what()).find("changed") != std::string::npos;
                }
                changed_after_open = changed_after_open && rejected;
            }
        }
        writeMultiPageFixture(stack_source, {first_frame, second_frame});
        fs::last_write_time(stack_source, original_time);
        require(changed_after_open, "a source changed after opening was decoded without notice");
        const auto unsupported_source = folder / "no-paper-area.tif";
        const cv::Mat unsupported_pixels(80, 100, CV_8UC3, cv::Scalar::all(0));
        writeTiff(unsupported_source, unsupported_pixels, {});
        const auto unsupported = openDocument(unsupported_source, analysis);
        const std::string crop_warning = "No page area could be identified for auto-crop.";
        for (const bool layers : {false, true})
            for (const std::string mode : {"tight", "loose"}) {
                RenderOptions crop_request;
                crop_request.crop = mode;
                crop_request.layer_crops = layers;
                std::vector<Message> warnings;
                PipelineCallbacks callbacks;
                callbacks.warning = [&](const Message &message) { warnings.push_back(message); };
                const std::vector<Message> expected{Message::fromEnglish(crop_warning)};
                const auto fallback =
                    renderPreview(unsupported, 0, crop_request, {700, 1000}, callbacks);
                require(fallback.bgr.size() == unsupported_pixels.size() &&
                            cv::norm(fallback.bgr, unsupported_pixels, cv::NORM_INF) == 0 &&
                            fallback.canvas.crop.is_null() &&
                            fallback.canvas.crop_failure_code == "NO_PAGE_AREA" &&
                            fallback.warnings == expected && warnings == expected,
                        "unsupported crop did not preview the unchanged full image and warning");
                warnings.clear();
                const auto exported = exportDocument(
                    unsupported, folder / ("fallback-" + mode + (layers ? "-layers" : "") + ".tif"),
                    crop_request, {}, callbacks);
                require(exported[0].size == unsupported_pixels.size() &&
                            exported[0].warnings == expected && warnings == expected &&
                            cv::norm(readImage(exported[0].output).bgr, unsupported_pixels,
                                     cv::NORM_INF) == 0,
                        "unsupported crop did not export the unchanged full image and warning");
            }
        bool invalid_crop_options = false;
        try {
            RenderOptions invalid;
            invalid.crop = "tight";
            invalid.height = -1;
            (void)renderPreview(unsupported, 0, invalid);
        } catch (const std::invalid_argument &) {
            invalid_crop_options = true;
        }
        require(invalid_crop_options, "crop fallback swallowed an invalid rendering option");
        bool cancelled = false;
        try {
            openDocument(source, analysis, {{}, [] { return true; }});
        } catch (const OperationCancelled &) {
            cancelled = true;
        }
        require(cancelled, "typed cancellation exception");
        json result = {{"passed", true},
                       {"automatic_identity_controls_pixel_exact", true},
                       {"edited_original_resampling_passes", 1},
                       {"full_frame_retained", true},
                       {"session_pixel_exact", true},
                       {"project_pixel_exact", true},
                       {"gui_metadata_roundtrip", true},
                       {"pending_only_project_roundtrip", true},
                       {"transaction_scoped_source_fingerprints", true},
                       {"multipage_tiff_frames_and_cached_modes", true},
                       {"cached_one_two_page_modes_pixel_exact", true},
                       {"page_enabled_roundtrip_modes_and_exports", true},
                       {"empty_project_roundtrip", true},
                       {"autocrop_failure_full_frame_and_warning", true},
                       {"per_page_analysis_scale_error_px", coordinate_error},
                       {"per_page_output_widths", {320, 600}},
                       {"legacy_session_project_compatible", true},
                       {"unicode_source_and_session", true},
                       {"custom_crop_width", cropped.size.width},
                       {"compression", "LZW"},
                       {"session_bytes", fs::file_size(session)},
                       {"visible_staff_handles", expected_staff_points}};
        result["music_rectangle_corners_roundtrip_reset_legacy"] = true;
        std::ofstream(folder / "results.json") << result.dump(2) << '\n';
        std::cout << result.dump(2) << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "pipeline check: " << error.what() << '\n';
        return 1;
    }
}
