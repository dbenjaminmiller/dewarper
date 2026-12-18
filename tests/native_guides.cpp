#include "dewarper/pipeline.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>

namespace fs = std::filesystem;
using namespace dewarper;

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
std::vector<ControlPoint> guidePoints(const Document &document, int guide) {
    std::vector<ControlPoint> points;
    for (const auto &control : document.pages.front().controls)
        if (control.guide_id == guide && control.edited)
            points.push_back(control);
    return points;
}
double offVertical(const Document &document, const std::vector<cv::Point2d> &feature, double x,
                   double length) {
    const auto distance = [&](cv::Point2d point) {
        return std::abs(sourceToPage(document, 0, point).x - x) / length;
    };
    double worst = distance(feature.front());
    for (std::size_t segment = 1; segment < feature.size(); ++segment)
        for (int i = 1; i <= 10; ++i)
            worst =
                std::max(worst, distance(feature[segment - 1] +
                                         (feature[segment] - feature[segment - 1]) * (i / 10.)));
    return worst;
}
cv::Point2d cornerSource(const Document &document, int corner) {
    for (const auto &control : document.pages.front().controls)
        if (control.music_corner == corner)
            return pageToSource(document, 0, control.position);
    throw std::runtime_error("a perspective rectangle corner went missing");
}
bool onlyRectangle(const Document &document) {
    const auto &controls = document.pages.front().controls;
    return controls.size() == 4 && perspectiveRectangleShown(document, 0) &&
           std::all_of(controls.begin(), controls.end(),
                       [](const ControlPoint &control) { return control.music_corner >= 0; });
}
double largestShift(const Document &a, const Document &b) {
    double largest = 0.;
    for (int y = 1; y < 14; ++y)
        for (int x = 1; x < 10; ++x) {
            const cv::Point2d source(x * 100., y * 100.);
            const auto apart = sourceToPage(a, 0, source) - sourceToPage(b, 0, source);
            largest = std::max(largest, cv::norm(apart));
        }
    return largest;
}
Document pageWithRule(const fs::path &path, const std::vector<cv::Point> &rule) {
    cv::Mat page(1400, 1000, CV_8UC3, cv::Scalar::all(245));
    for (int row = 0; row < 12; ++row)
        cv::rectangle(page, {220, 200 + row * 80}, {820, 212 + row * 80}, {40, 40, 40}, cv::FILLED);
    cv::polylines(page, rule, false, {20, 20, 20}, 3);
    cv::imwrite(path.string(), page);
    return openDocument(path);
}
} // namespace

int main(int argc, char **argv) {
    try {
        const fs::path folder =
            argc > 1 ? fs::u8path(argv[1]) : fs::temp_directory_path() / "dewarper-guide-check";
        fs::create_directories(folder);
        const cv::Point2d top(140, 150), bottom(180, 1250);
        const std::vector<cv::Point2d> rule{top, bottom};
        const auto automatic = pageWithRule(folder / "leaning-rule.png", {top, bottom});

        {
            auto document = automatic;
            const auto from = sourceToPage(document, 0, top),
                       to = sourceToPage(document, 0, bottom);
            const double length = std::abs(to.y - from.y);
            const cv::Point2d far_top(800, 150), far_bottom(800, 1250);
            const auto far_top_before = sourceToPage(document, 0, far_top),
                       far_bottom_before = sourceToPage(document, 0, far_bottom);
            const int guide = addGuide(document, 0, from, to, 0);
            require(guidePoints(document, guide).size() == 2, "a guide did not have two points");
            require(offVertical(document, rule, (from.x + to.x) / 2, length) < 1e-6,
                    "the guided rule is not vertical");
            const double top_shift = sourceToPage(document, 0, top).x - from.x;
            require(sourceToPage(document, 0, far_top).x - far_top_before.x > top_shift * .25 &&
                        far_bottom_before.x - sourceToPage(document, 0, far_bottom).x >
                            top_shift * .25,
                    "the page did not follow the guide as a whole");
            require(!automaticControlPoints(document, 0), "a guide left the controls automatic");

            const auto session = folder / "guide.dewarper";
            saveSession(session, document);
            const auto restored = loadSession(session);
            require(guidePoints(restored, guide).size() == 2 &&
                        offVertical(restored, rule, (from.x + to.x) / 2, length) < 1e-6,
                    "the guide did not survive a session round trip");

            auto fine = document;
            fine.pages[0].model.height_grid = cv::Mat::zeros(96, 96, CV_64F);
            fine.pages[0].model.offset_grid = cv::Mat::zeros(96, 96, CV_64FC2);
            fine.pages[0].model.height_bounds = std::array<double, 4>{-1., -1., 1., 1.};
            saveSession(session, fine);
            const auto reread = loadSession(session).pages[0].model;
            require(reread.height_grid.size() == cv::Size(96, 96) &&
                        reread.offset_grid.size() == cv::Size(96, 96),
                    "a 96-knot relief did not survive a session round trip");

            removeControlPoint(document, 0, guidePoints(document, guide).front().id);
            require(guidePoints(document, guide).empty() && !document.pages[0].keystone,
                    "removing a guide point left half a guide or its correction");
        }

        {
            auto document = automatic;
            const auto foot = sourceToPage(document, 0, bottom),
                       head = sourceToPage(document, 0, top);
            const int guide = addGuide(document, 0, foot, {foot.x, head.y}, 0);
            require(offVertical(document, {bottom}, foot.x, 1.) < 1e-9 &&
                        cv::norm(sourceToPage(document, 0, top) - head) < 1e-9,
                    "a guide over content already vertical changed the page");
            std::uint64_t top_point = 0;
            for (const auto &point : guidePoints(document, guide))
                if (point.position.y < foot.y)
                    top_point = point.id;
            moveControlPoint(document, 0, top_point, head);
            const double length = std::abs(foot.y - head.y);
            require(offVertical(document, rule, foot.x, length) < 1e-6,
                    "the content chosen for the guide did not come onto its line");
        }

        {
            const cv::Point2d bow(185, 700);
            auto document =
                pageWithRule(folder / "bowed-rule.png",
                             {cv::Point(140, 150), cv::Point(185, 700), cv::Point(140, 1250)});
            const std::vector<cv::Point2d> bowed{{140, 150}, bow, {140, 1250}};
            const auto from = sourceToPage(document, 0, bowed.front()),
                       to = sourceToPage(document, 0, bowed.back());
            const double length = std::abs(to.y - from.y);
            const int guide = addGuide(document, 0, from, to, 0);
            const auto straight = document;
            const auto endpoints = guidePoints(document, guide);
            const double line = (from.x + to.x) / 2;
            require(offVertical(document, {bow}, line, length) > .02,
                    "the bow was straight before a point was added to it");
            addGuidePoint(document, 0, guide, sourceToPage(document, 0, bow));
            require(guidePoints(document, guide).size() == 3 &&
                        offVertical(document, {bow}, line, length) < 1e-6 &&
                        offVertical(document, bowed, line, length) < .01,
                    "the added point did not bring the bow onto the guide");
            straightenGuide(document, 0, guide);
            const auto points = guidePoints(document, guide);
            require(points.size() == 2 && points[0].id == endpoints[0].id &&
                        points[1].id == endpoints[1].id &&
                        points[0].position == endpoints[0].position &&
                        points[1].position == endpoints[1].position,
                    "straightening a bowed guide did not retain only its original endpoints");
            require(largestShift(document, straight) < 1e-9 * length,
                    "straightening retained the interior point's bend");
            straightenGuide(document, 0, guide);
            const auto session = folder / "straightened-guide.dewarper";
            saveSession(session, document);
            const auto restored = loadSession(session);
            require(guidePoints(restored, guide).size() == 2 &&
                        largestShift(restored, straight) < 1e-9 * length,
                    "a repeated straightening or session round trip restored an interior bend");
        }

        for (bool reversed : {false, true}) {
            auto document = automatic;
            const auto from = sourceToPage(document, 0, top),
                       to = sourceToPage(document, 0, bottom);
            const int plain =
                addGuide(document, 0, reversed ? to : from, reversed ? from : to, 0, false);
            std::vector<ControlPoint> before;
            for (const auto &control : document.pages[0].controls)
                if (control.guide_id == plain)
                    before.push_back(control);
            require(guidePoints(document, plain).empty(), "a plain guide has points");
            straightenGuide(document, 0, plain);
            const auto points = guidePoints(document, plain);
            require(points.size() == 2 && points[0].id == before.front().id &&
                        points[1].id == before.back().id &&
                        std::count_if(
                            document.pages[0].controls.begin(), document.pages[0].controls.end(),
                            [&](const auto &control) { return control.guide_id == plain; }) == 2,
                    "straightening a plain guide did not retain only its two endpoints");
            require(offVertical(document, rule, points.front().position.x,
                                std::abs(to.y - from.y)) < 1e-6,
                    "the straightened guide's content is not vertical");
        }

        {
            auto document = automatic;
            const auto from = sourceToPage(document, 0, {220, 206}),
                       to = sourceToPage(document, 0, {820, 206});
            const int guide = addGuide(document, 0, to, from, 1);
            const auto straight = document;
            const auto endpoints = guidePoints(document, guide);
            const double length = std::abs(to.x - from.x);
            addGuidePoint(document, 0, guide, (from + to) * .5 + cv::Point2d(0, .01 * length));
            require(largestShift(document, straight) > .001 * length,
                    "the horizontal straightening fixture has no bend");
            straightenGuide(document, 0, guide);
            const auto points = guidePoints(document, guide);
            require(points.size() == 2 && points[0].id == endpoints[0].id &&
                        points[1].id == endpoints[1].id &&
                        points[0].position == endpoints[0].position &&
                        points[1].position == endpoints[1].position &&
                        largestShift(document, straight) < 1e-9 * length,
                    "straightening a horizontal guide changed its ends or retained its bend");
        }

        {
            const std::vector<cv::Point2d> bowed{{140, 150}, {185, 700}, {140, 1250}};
            auto document =
                pageWithRule(folder / "long-bowed-rule.png",
                             {cv::Point(140, 150), cv::Point(185, 700), cv::Point(140, 1250)});
            const auto blank = document;
            const auto from = sourceToPage(document, 0, bowed.front()),
                       to = sourceToPage(document, 0, bowed.back());
            const double length = std::abs(to.y - from.y), line = (from.x + to.x) / 2;
            std::uint64_t id = 0;
            for (const auto &control : document.pages[0].controls)
                id = std::max(id, control.id);
            const auto straightGuide = [&](std::vector<ControlPoint> &into, int guide,
                                           const std::vector<cv::Point2d> &content, int count,
                                           double x) {
                for (int i = 0; i < count; ++i) {
                    const double t = (content.size() - 1) * (i / (count - 1.));
                    const auto segment = std::min<std::size_t>(content.size() - 2, std::size_t(t));
                    const auto source = content[segment] +
                                        (content[segment + 1] - content[segment]) * (t - segment);
                    const auto anchor = sourceToPage(blank, 0, source);
                    ControlPoint point{++id, anchor, {x, anchor.y}, true};
                    point.guide_id = guide;
                    point.guide_axis = 0;
                    into.push_back(point);
                }
            };
            auto controls = document.pages[0].controls;
            straightGuide(controls, 100, bowed, 200, line);
            setControlPoints(document, 0, controls);
            require(offVertical(document, bowed, line, length) < 1e-3,
                    "a straight guide of many points did not straighten its content");
            const auto source = bowed[0] + (bowed[1] - bowed[0]) * .45;
            const auto height = sourceToPage(document, 0, source).y;
            std::uint64_t moved = 0;
            double nearest = 1e300;
            for (const auto &point : guidePoints(document, 100))
                if (std::abs(point.position.y - height) < nearest) {
                    nearest = std::abs(point.position.y - height);
                    moved = point.id;
                }
            const cv::Point2d aside = source + cv::Point2d(5, 0);
            moveControlPoint(document, 0, moved, sourceToPage(document, 0, aside));
            require(std::abs(sourceToPage(document, 0, aside).x - line) < 1e-6 * length,
                    "a point moved on a straight guide of many points did not count");
            auto many = blank.pages[0].controls;
            for (int guide = 0; guide < 17; ++guide) {
                const double x = 250 + 30 * guide;
                straightGuide(many, 200 + guide, {{x, 200}, {x, 1200}}, 25,
                              sourceToPage(blank, 0, {x, 700}).x);
            }
            const auto before = document;
            bool refused = false;
            try {
                setControlPoints(document, 0, many);
            } catch (const Error &) {
                refused = true;
            }
            require(refused &&
                        document.pages[0].controls.size() == before.pages[0].controls.size() &&
                        document.pages[0].keystone == before.pages[0].keystone,
                    "too many edited points were not refused, or changed the page");
        }

        {
            auto document = automatic;
            const auto from = sourceToPage(document, 0, top),
                       to = sourceToPage(document, 0, bottom);
            const double length = std::abs(to.y - from.y);
            const auto probe = cv::Point2d(500, 700);
            const auto before = sourceToPage(document, 0, probe);
            const int plain = addGuide(document, 0, from + cv::Point2d(.05, 0),
                                       to + cv::Point2d(.05, 0), 0, false);
            require(cv::norm(sourceToPage(document, 0, probe) - before) < 1e-4 * length,
                    "adding a plain guide changed the page");
            removeGuide(document, 0, plain);
            for (const auto &control : document.pages.front().controls)
                require(control.guide_id != plain, "removed guide left handles behind");
            const auto count = document.pages.front().controls.size();
            bool refused = false;
            try {
                removeGuide(document, 0, -1);
            } catch (const std::invalid_argument &) {
                refused = true;
            }
            require(refused && document.pages.front().controls.size() == count,
                    "removing guide -1 removed the controls of no guide");
        }
        {
            auto document = automatic;
            const auto centre = sourceToPage(document, 0, {500, 700});
            moveControlPoint(document, 0, addControlPoint(document, 0, centre),
                             centre + cv::Point2d(12, 8));
            const auto corrected = document;
            const auto bounds = corrected.pages[0].model.music_bounds;
            const auto unchanged = [&](const Document &edited) {
                return largestShift(edited, corrected) < 1e-9 * (bounds[2] - bounds[0]);
            };
            addGuide(document, 0, sourceToPage(document, 0, {200, 300}),
                     sourceToPage(document, 0, {200, 600}), 0, false);
            addGuide(document, 0, sourceToPage(document, 0, {450, 650}),
                     sourceToPage(document, 0, {450, 800}), 0, false);
            require(unchanged(document), "a plain guide changed a corrected page");
            const auto session = folder / "plain-guides.dewarper";
            saveSession(session, document);
            require(unchanged(loadSession(session)),
                    "a corrected page with plain guides changed in a session round trip");
        }

        {
            const auto from = sourceToPage(automatic, 0, top),
                       to = sourceToPage(automatic, 0, bottom);
            const auto legacy = folder / "alpha3-guide.dewarper";
            saveSession(legacy, automatic);
            auto data = readProjectJson(legacy);
            auto &page = data["pages"][0];
            page.erase("placed_corners");
            page.erase("automatic_model");
            if (!page.contains("controls")) {
                page.erase("automatic_controls");
                page["controls"] = nlohmann::json::array();
                for (const auto &control : automatic.pages[0].controls)
                    page["controls"].push_back(
                        {{"id", control.id},
                         {"anchor", {control.anchor.x, control.anchor.y}},
                         {"position", {control.position.x, control.position.y}},
                         {"edited", control.edited},
                         {"music_corner", control.music_corner},
                         {"guide_id", control.guide_id},
                         {"guide_axis", control.guide_axis}});
            }
            std::uint64_t id = 0;
            for (auto &control : page["controls"]) {
                control.erase("rectangle_side");
                id = std::max(id, control["id"].get<std::uint64_t>());
            }
            for (int i = 0; i < 9; ++i) {
                const auto drawn = from + (to - from) * (i / 8.);
                page["controls"].push_back({{"id", ++id},
                                            {"anchor", {drawn.x, drawn.y}},
                                            {"position", {(from.x + to.x) / 2, drawn.y}},
                                            {"edited", true},
                                            {"music_corner", -1},
                                            {"guide_id", 0},
                                            {"guide_axis", 0}});
            }
            std::ofstream(legacy) << data.dump(2);
            auto document = loadSession(legacy);
            require(!document.pages[0].keystone,
                    "an alpha3 project gained a perspective on opening");
            const auto opened = document;
            const auto unchanged = [&](const Document &edited) {
                return largestShift(edited, opened) < 1e-9 * std::abs(to.y - from.y);
            };
            const auto far = sourceToPage(document, 0, {900, 1350});
            removeControlPoint(document, 0, addControlPoint(document, 0, far));
            require(unchanged(document), "an edit elsewhere changed an alpha3 project");
            const int level = addGuide(document, 0, sourceToPage(document, 0, {220, 206}),
                                       sourceToPage(document, 0, {820, 206}), 1);
            require(unchanged(document), "a new guide made an alpha3 guide set the perspective");
            const auto resaved = folder / "alpha3-guide-resaved.dewarper";
            saveSession(resaved, document);
            document = loadSession(resaved);
            removeGuide(document, 0, level);
            require(unchanged(document), "an edit elsewhere changed a resaved alpha3 project");
            moveGuide(document, 0, 0, {-.01 * std::abs(to.y - from.y), 0});
            require(document.pages[0].keystone.has_value(),
                    "a changed alpha3 guide did not join the page's perspective");
        }

        {
            auto document = automatic;
            const int guide = addGuide(document, 0, sourceToPage(document, 0, top),
                                       sourceToPage(document, 0, bottom), 0);
            resetControlPoints(document, 0);
            require(guidePoints(document, guide).empty() && !document.pages[0].keystone &&
                        automaticControlPoints(document, 0),
                    "reset did not restore the automatic controls");
            addGuide(document, 0, sourceToPage(document, 0, top), sourceToPage(document, 0, bottom),
                     0);
            clearControlPoints(document, 0);
            require(document.pages[0].controls.empty() && !document.pages[0].keystone,
                    "clearing left controls or a correction");
            const auto moved = sourceToPage(document, 0, bottom) - sourceToPage(document, 0, top);
            require(cv::norm(moved - (bottom - top) * document.analysis_scale) < 1e-6,
                    "clearing kept the automatic correction");
            require(!controlPointsClearable(document, 0) && !automaticControlPoints(document, 0),
                    "a cleared page can be cleared again or counts as automatic");
            const auto cleared = folder / "cleared.dewarper";
            saveSession(cleared, document, {});
            document = loadSession(cleared);
            resetControlPoints(document, 0);
            require(automaticControlPoints(document, 0) &&
                        document.pages[0].model.music_bounds ==
                            automatic.pages[0].model.music_bounds,
                    "reset did not restore the automatic correction after a session round trip");
        }

        {
            auto document = automatic;
            clearControlPoints(document, 0);
            const auto cleared = document;
            const auto bounds = cleared.pages[0].model.music_bounds;
            const double width = bounds[2] - bounds[0];
            const auto at = sourceToPage(document, 0, {500, 700});
            moveControlPoint(document, 0, addControlPoint(document, 0, at),
                             sourceToPage(document, 0, {520, 700}));
            double farthest = 0.;
            for (const cv::Point2d source : {cv::Point2d(100, 100), cv::Point2d(900, 100),
                                             cv::Point2d(100, 1300), cv::Point2d(900, 1300)})
                farthest = std::max(farthest, cv::norm(sourceToPage(document, 0, source) -
                                                       sourceToPage(cleared, 0, source)));
            require(farthest < .01 * width,
                    "a control point dragged on a cleared page moved all of it");
            document = cleared;
            std::vector<ControlPoint> nearly;
            for (int i = 0; i < 5; ++i) {
                const cv::Point2d place(bounds[0] + .2 * width + (i % 2 ? .01 : -.01),
                                        bounds[1] + .2 * (bounds[3] - bounds[1]) * (i + 1));
                ControlPoint point{std::uint64_t(i + 1), place + cv::Point2d(4, i % 2 ? 8 : -8),
                                   place, true};
                point.guide_id = 0;
                point.guide_axis = 0;
                nearly.push_back(point);
            }
            document.pages[0].controls = nearly;
            const auto canvas = pageCanvas(document, 0), plain = pageCanvas(cleared, 0);
            require(canvas.size.width < 2 * plain.size.width &&
                        canvas.size.height < 2 * plain.size.height,
                    "a guide nearly on one line stretched a cleared page");
        }

        {
            auto document = automatic;
            require(!perspectiveRectangleShown(document, 0) &&
                        !perspectiveRectangleResettable(document, 0),
                    "a document page has a perspective rectangle to begin with");
            const auto probe = sourceToPage(document, 0, {500, 700});
            addPerspectiveRectangle(document, 0);
            require(perspectiveRectangleShown(document, 0) && !document.pages[0].keystone &&
                        cv::norm(sourceToPage(document, 0, {500, 700}) - probe) < 1e-9,
                    "an inserted perspective rectangle changed the page");
            const auto bounds = document.pages[0].model.music_bounds;
            std::uint64_t corner = 0;
            for (const auto &control : document.pages[0].controls)
                if (control.music_corner == 1)
                    corner = control.id;
            const cv::Point2d target(bounds[2] + .02 * (bounds[2] - bounds[0]), bounds[1]);
            const auto target_source = pageToSource(document, 0, target);
            moveControlPoint(document, 0, corner, target);
            require(musicCornerCorrected(document, 0, 1) &&
                        cv::norm(pageToSource(document, 0, {bounds[2], bounds[1]}) -
                                 target_source) < 1e-6,
                    "a corner of an inserted rectangle did not correct the perspective");
            const auto corrected = document;
            addGuide(document, 0, sourceToPage(document, 0, top), sourceToPage(document, 0, bottom),
                     0);
            addControlPoint(document, 0, sourceToPage(document, 0, {500, 900}));
            clearControlPoints(document, 0);
            const auto kept = [&](const Document &cleared) {
                return onlyRectangle(cleared) && musicCornerCorrected(cleared, 0, 1) &&
                       cv::norm(cornerSource(cleared, 1) - target_source) < 1e-3 &&
                       !controlPointsClearable(cleared, 0);
            };
            require(kept(document) && document.pages[0].automatic_model,
                    "deleting all control points of a document page took its rectangle, its "
                    "corner's correction or its automatic correction");
            const auto session = folder / "cleared-rectangle.dewarper";
            saveSession(session, document, {});
            document = loadSession(session);
            require(kept(document), "a rectangle kept by deleting all control points changed "
                                    "after reopening the session");
            resetControlPoints(document, 0);
            require(automaticControlPoints(document, 0) && musicCornerCorrected(document, 0, 1) &&
                        cv::norm(cornerSource(document, 1) - target_source) < 1e-3,
                    "resetting after deleting all control points lost the rectangle's correction");
            removePerspectiveRectangle(document, 0);
            require(largestShift(document, automatic) < 1e-9,
                    "resetting after deleting all control points did not restore the document's "
                    "automatic correction");
            document = corrected;
            require(musicCornerCorrected(document, 0, 1) &&
                        cv::norm(pageToSource(document, 0, {bounds[2], bounds[1]}) -
                                 target_source) < 1e-6,
                    "clearing mutated the saved correction used by undo");
            removePerspectiveRectangle(document, 0);
            bool refused = false;
            try {
                resetPerspectiveRectangle(document, 0);
            } catch (const std::invalid_argument &) {
                refused = true;
            }
            require(refused, "a document page's rectangle was reset to an automatic one");
        }

        {
            auto document = automatic;
            addPerspectiveRectangle(document, 0);
            const auto bounds = document.pages[0].model.music_bounds;
            std::uint64_t corner = 0;
            for (const auto &control : document.pages[0].controls)
                if (control.music_corner == 1)
                    corner = control.id;
            moveControlPoint(document, 0, corner,
                             {bounds[2] + .02 * (bounds[2] - bounds[0]), bounds[1]});
            removeControlPoint(document, 0, corner);
            const auto corners = std::count_if(
                document.pages[0].controls.begin(), document.pages[0].controls.end(),
                [](const ControlPoint &control) { return control.music_corner >= 0; });
            require(corners == 4 && !musicCornerCorrected(document, 0, 1) &&
                        !document.pages[0].keystone,
                    "removing a corner of the perspective rectangle did not reset it");
            auto controls = document.pages[0].controls;
            controls.erase(std::remove_if(controls.begin(), controls.end(),
                                          [](const ControlPoint &control) {
                                              return control.music_corner == 3;
                                          }),
                           controls.end());
            setControlPoints(document, 0, controls);
            clearControlPoints(document, 0);
            require(onlyRectangle(document),
                    "deleting all control points did not keep a rectangle missing a corner whole");
            resetControlPoints(document, 0);
        }

        {
            const auto path = folder / "blank-rectangle.png";
            cv::imwrite(path.string(), cv::Mat(320, 240, CV_8UC3, cv::Scalar::all(245)));
            auto document = openDocument(path);
            clearControlPoints(document, 0);
            require(!controlPointsClearable(document, 0), "a cleared blank page remains clearable");
            const auto cleared = document;
            addPerspectiveRectangle(document, 0);
            require(!controlPointsClearable(document, 0),
                    "a rectangle alone on a cleared pass-through page has points to delete");
            addControlPoint(document, 0, sourceToPage(document, 0, {120, 160}));
            require(controlPointsClearable(document, 0),
                    "a point added to a cleared pass-through page cannot be deleted");
            clearControlPoints(document, 0);
            require(onlyRectangle(document) && !document.pages[0].keystone &&
                        !controlPointsClearable(document, 0) &&
                        largestShift(document, cleared) < 1e-9,
                    "deleting all control points of a pass-through page took its rectangle or "
                    "changed its identity map");
        }

        {
            auto document = automatic;
            addPerspectiveRectangle(document, 0);
            const auto bounds = document.pages[0].model.music_bounds;
            std::uint64_t corner = 0;
            for (const auto &control : document.pages[0].controls)
                if (control.music_corner == 1)
                    corner = control.id;
            const auto before = document;
            moveControlPoint(document, 0, corner,
                             {bounds[0] - .4 * (bounds[2] - bounds[0]), bounds[1]});
            require(largestShift(document, before) < 1e-9 * (bounds[2] - bounds[0]),
                    "a corner dragged across the page squashed it");
        }

        {
            auto document = automatic;
            const auto from = sourceToPage(document, 0, {600, 150}),
                       to = sourceToPage(document, 0, {600, 1250});
            const int guide = addGuide(document, 0, from, to, 0);
            const cv::Point2d offset(-.2 * std::abs(to.y - from.y), .05 * std::abs(to.y - from.y));
            std::vector<cv::Point2d> contents;
            for (const auto &point : guidePoints(document, guide))
                contents.push_back(pageToSource(document, 0, point.position + offset));
            const double line = guidePoints(document, guide).front().position.x;
            moveGuide(document, 0, guide, offset);
            const auto points = guidePoints(document, guide);
            require(points.size() == 2, "moving a guide changed its points");
            for (std::size_t i = 0; i < points.size(); ++i)
                require(std::abs(points[i].position.x - (line + offset.x)) < 1e-9 &&
                            cv::norm(pageToSource(document, 0, points[i].position) - contents[i]) <
                                1e-6,
                        "a moved guide's point does not mark the content under its new place");
        }

        {
            auto document = automatic;
            const auto bounds = document.pages[0].model.music_bounds;
            const std::array<cv::Point2d, 4> rectangle = {
                cv::Point2d(bounds[0], bounds[1]), cv::Point2d(bounds[2], bounds[1]),
                cv::Point2d(bounds[2], bounds[3]), cv::Point2d(bounds[0], bounds[3])};
            const double diagonal = cv::norm(rectangle[2] - rectangle[0]);
            const auto cornerMoved = [&](const Document &edited) {
                double farthest = 0.;
                if (const auto &keystone = edited.pages[0].keystone)
                    for (int corner = 0; corner < 4; ++corner)
                        farthest =
                            std::max(farthest, cv::norm((*keystone)[corner] - rectangle[corner]));
                return farthest / diagonal;
            };
            const cv::Point2d slanted_left(220, 426), slanted_right(820, 466);
            for (int row = 0; row < 8; ++row) {
                const double y = 206 + row * 80;
                if (row == 3)
                    addGuide(document, 0, sourceToPage(document, 0, slanted_left),
                             sourceToPage(document, 0, slanted_right), 1);
                else
                    addGuide(document, 0, sourceToPage(document, 0, {220, y}),
                             sourceToPage(document, 0, {820, y}), 1);
            }
            require(cornerMoved(document) < .01,
                    "a slanted guide turned the whole page against the level rows");
            require(std::abs(sourceToPage(document, 0, slanted_left).y -
                             sourceToPage(document, 0, slanted_right).y) < 1e-6 * diagonal,
                    "the slanted guide's content did not come onto its line");
            document = automatic;
            for (int row = 0; row < 12; ++row) {
                const double y = 206 + row * 80,
                             tilt = (row % 2 ? 10. : -10.) * (1 + .3 * (row % 3));
                addGuide(document, 0, sourceToPage(document, 0, {220, y - tilt}),
                         sourceToPage(document, 0, {820, y + tilt}), 1);
            }
            require(cornerMoved(document) < .03,
                    "guides that disagree at every row distorted the whole page");
        }

        {
            auto document = automatic;
            const auto page_at = [&](double x, double y) {
                return sourceToPage(document, 0, {x, y});
            };
            const double length = cv::norm(page_at(300, 1000) - page_at(300, 400));
            const int level = addGuide(document, 0, page_at(220, 206), page_at(820, 206), 1);
            const int first = addGuide(document, 0, page_at(300, 400), page_at(300, 1000), 0);
            const int second = addGuide(document, 0, page_at(700, 400), page_at(700, 1000), 0);
            moveControlPoint(document, 0, guidePoints(document, second).back().id,
                             page_at(100, 1000));
            require(guidePoints(document, second).size() == 2,
                    "a contradictory guide move was refused");
            const auto level_points = guidePoints(document, level),
                       first_points = guidePoints(document, first);
            require(level_points[0].position.y == level_points[1].position.y &&
                        first_points[0].position.x == first_points[1].position.x &&
                        std::abs(sourceToPage(document, 0, {220, 206}).y -
                                 sourceToPage(document, 0, {820, 206}).y) < 1e-6 * length,
                    "a contradictory guide move loosened the other guides");
            const auto contradicted = document;
            removeControlPoint(document, 0, addControlPoint(document, 0, page_at(900, 1350)));
            require(largestShift(document, contradicted) < 1e-9 * length,
                    "an edit elsewhere moved a page with contradictory guides");
            (void)renderPreview(document, 0, {}, {300, 400});
        }

        bool rejected = false;
        try {
            auto document = automatic;
            const auto from = sourceToPage(document, 0, top);
            addGuide(document, 0, from, from, 0);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "a zero-length guide was accepted");
        rejected = false;
        try {
            auto document = automatic;
            addGuide(document, 0, sourceToPage(document, 0, {300, 700}),
                     sourceToPage(document, 0, {700, 700}), 0);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "a vertical guide drawn sideways was accepted");
        {
            auto document = automatic;
            const auto from = sourceToPage(document, 0, {300, 400}),
                       to = sourceToPage(document, 0, {300, 1000});
            const int guide = addGuide(document, 0, from, to, 0);
            const auto before = document.pages[0].controls;
            rejected = false;
            try {
                moveControlPoint(document, 0, guidePoints(document, guide).front().id,
                                 {from.x - 50, to.y});
            } catch (const Error &) {
                rejected = true;
            }
            const auto &after = document.pages[0].controls;
            require(rejected && after.size() == before.size() &&
                        std::equal(after.begin(), after.end(), before.begin(),
                                   [](const ControlPoint &a, const ControlPoint &b) {
                                       return a.id == b.id && a.position == b.position &&
                                              a.anchor == b.anchor;
                                   }),
                    "a guide point dragged level with the guide's other was accepted");
        }
        {
            auto document = automatic;
            const cv::Point2d source(500, 700);
            const auto place = sourceToPage(document, 0, source);
            const double pixel =
                cv::norm(sourceToPage(document, 0, source + cv::Point2d(1, 0)) - place);
            const auto first = addControlPoint(document, 0, place);
            moveControlPoint(document, 0, first, place + cv::Point2d(3 * pixel, 0));
            const auto second = addControlPoint(document, 0, sourceToPage(document, 0, {500, 900}));
            cv::Point2d destination;
            for (const auto &control : document.pages[0].controls)
                if (control.id == first)
                    destination = control.position;
            const auto refused = [&](auto edit) {
                const auto before = document.pages[0].controls;
                std::string message;
                try {
                    edit();
                } catch (const Error &error) {
                    message = describe(error).english();
                }
                const auto &after = document.pages[0].controls;
                return message == "Staff points placed too close together." &&
                       after.size() == before.size() &&
                       std::equal(after.begin(), after.end(), before.begin(),
                                  [](const ControlPoint &a, const ControlPoint &b) {
                                      return a.id == b.id && a.position == b.position &&
                                             a.anchor == b.anchor;
                                  });
            };
            require(refused([&] { moveControlPoint(document, 0, second, destination); }),
                    "a control point moved onto another was not refused as too close");
            require(refused([&] {
                        moveControlPoint(document, 0, second,
                                         destination + cv::Point2d(0, pixel / 4));
                    }),
                    "a control point moved a quarter pixel from another was not refused");
            require(refused([&] {
                        auto controls = document.pages[0].controls;
                        for (auto &control : controls)
                            if (control.id == second)
                                control.position = destination;
                        setControlPoints(document, 0, controls);
                    }),
                    "two controls set on one place were not refused as too close");
            addControlPoint(document, 0, destination + cv::Point2d(0, pixel / 2));
        }
        {
            auto document = automatic;
            const auto page_at = [&](double x, double y) {
                return sourceToPage(automatic, 0, {x, y});
            };
            const auto control = [](const Document &edited, std::uint64_t id) {
                for (const auto &point : edited.pages[0].controls)
                    if (point.id == id)
                        return point;
                throw std::runtime_error("a control point went missing");
            };
            const auto same = [](const Document &a, const Document &b) {
                const auto &first = a.pages[0].controls, &second = b.pages[0].controls;
                return a.pages[0].keystone == b.pages[0].keystone &&
                       first.size() == second.size() &&
                       std::equal(first.begin(), first.end(), second.begin(),
                                  [](const ControlPoint &p, const ControlPoint &q) {
                                      return p.id == q.id && p.position == q.position &&
                                             p.anchor == q.anchor && p.edited == q.edited &&
                                             p.guide_id == q.guide_id;
                                  });
            };
            addPerspectiveRectangle(document, 0);
            const auto bounds = document.pages[0].model.music_bounds;
            const double width = bounds[2] - bounds[0];
            std::uint64_t corner = 0;
            for (const auto &point : document.pages[0].controls)
                if (point.music_corner == 1)
                    corner = point.id;
            moveControlPoint(document, 0, corner, {bounds[2] + .02 * width, bounds[1]});
            const int pair = addGuide(document, 0, page_at(300, 400), page_at(300, 1000), 0);
            const int triple = addGuide(document, 0, page_at(700, 400), page_at(700, 1000), 0);
            addGuidePoint(document, 0, triple, page_at(700, 700));
            const auto first = addControlPoint(document, 0, page_at(450, 500));
            const auto second = addControlPoint(document, 0, page_at(550, 900));
            const auto before = document;
            const auto triple_point = guidePoints(document, triple).front().id;

            removeControlPoints(
                document, 0,
                {corner, guidePoints(document, pair).front().id, triple_point, first, second});
            auto controls = before.pages[0].controls;
            controls.erase(std::remove_if(controls.begin(), controls.end(),
                                          [&](const ControlPoint &point) {
                                              return point.guide_id == pair ||
                                                     point.id == triple_point ||
                                                     point.id == first || point.id == second;
                                          }),
                           controls.end());
            auto expected = before;
            setControlPoints(expected, 0, controls);
            require(same(document, expected) && guidePoints(document, pair).empty() &&
                        guidePoints(document, triple).size() == 2 &&
                        musicCornerCorrected(document, 0, 1),
                    "deleting several points did not delete each in one commit, sparing corners");

            document = before;
            const cv::Point2d offset(.03 * width, -.02 * width);
            moveControlPoints(document, 0, {corner, first, second, first}, offset);
            controls = before.pages[0].controls;
            for (auto &point : controls)
                if (point.id == first || point.id == second)
                    point.position += offset;
            expected = before;
            setControlPoints(expected, 0, controls);
            require(same(document, expected) &&
                        control(document, first).position ==
                            control(before, first).position + offset &&
                        musicCornerCorrected(document, 0, 1),
                    "moving several points did not move each by the offset in one commit, "
                    "sparing corners");

            document = before;
            const auto third =
                addControlPoint(document, 0, control(document, first).position + offset);
            const auto refused = [&](auto edit) {
                const auto unchanged = document;
                try {
                    edit();
                } catch (const std::exception &) {
                    return same(document, unchanged);
                }
                return false;
            };
            require(refused([&] { moveControlPoints(document, 0, {first, second}, offset); }),
                    "points moved onto another were not refused, or changed the page");
            require(refused([&] { removeControlPoints(document, 0, {first, 999999}); }) &&
                        refused([&] { moveControlPoints(document, 0, {first, 999999}, offset); }),
                    "an unknown point in several was not refused, or changed the page");
            require(refused([&] { removeControlPoints(document, 0, {corner}); }) &&
                        refused([&] { moveControlPoints(document, 0, {corner}, offset); }),
                    "a corner alone was deleted or moved as one of several points");
            moveControlPoints(document, 0, {first, third}, offset);
            require(control(document, first).position == control(before, first).position + offset,
                    "a point moved into the place of another moved with it was refused");

            document = before;
            const cv::Point2d to_first = control(before, first).position + offset,
                              to_second = control(before, second).position - offset;
            moveControlPointsTo(
                document, 0,
                {{corner, {0., 0.}}, {first, to_first}, {second, to_second}, {first, to_second}});
            controls = before.pages[0].controls;
            for (auto &point : controls)
                if (point.id == first)
                    point.position = to_first;
                else if (point.id == second)
                    point.position = to_second;
            expected = before;
            setControlPoints(expected, 0, controls);
            require(same(document, expected) && musicCornerCorrected(document, 0, 1),
                    "moving several points each to its own place did not move them in one "
                    "commit, sparing corners");
            document = before;
            require(refused([&] {
                        moveControlPointsTo(document, 0, {{first, to_first}, {999999, to_first}});
                    }) &&
                        refused([&] {
                            moveControlPointsTo(
                                document, 0,
                                {{first, {std::numeric_limits<double>::infinity(), 0.}}});
                        }),
                    "an unknown point or a place off the page was not refused, or changed it");
        }
        std::cout << "Guide checks passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
