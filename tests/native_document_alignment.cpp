#include "dewarper/document_alignment.hpp"
#include "../src/page_support.hpp"
#include "../src/document_observations.hpp"
#include <oneapi/tbb/task_arena.h>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace dewarper;
using Points = std::vector<cv::Point2d>;
static double residual(const PageModel &m, const std::vector<Points> &lines) {
    double total = 0.;
    std::size_t count = 0;
    for (const auto &line : lines) {
        const auto q = m.inverse(line);
        double mean = 0.;
        for (auto p : q)
            mean += p.y;
        mean /= q.size();
        for (auto p : q) {
            total += std::pow((p.y - mean) * m.pixel_scale, 2);
            ++count;
        }
    }
    return std::sqrt(total / count);
}
static void checkScale(const PageModel &base) {
    std::vector<Points> rows;
    for (int j = 0; j < 42; ++j) {
        Points line;
        const double y = -.52 + j * .025;
        for (int i = 0; i <= 48; ++i) {
            const double x = -.45 + .9 * i / 48.;
            const double jitter = std::sin(.85 * i + 3.2 * j) + .3 * std::cos(7.83 * j + i);
            line.push_back(base.forward(cv::Point2d{x, y + .003 * x + jitter / base.pixel_scale}));
        }
        rows.push_back(line);
    }
    const auto fit =
        refineDocumentAlignment(base, rows, std::vector<int>(rows.size(), 1), {1000, 1200});
    for (double x : {-.38, 0., .38}) {
        const auto a = fit.inverse(base.forward(cv::Point2d{x, -.45}));
        const auto b = fit.inverse(base.forward(cv::Point2d{x, .45}));
        if (std::abs(b.y - a.y - .9) > .015)
            throw std::runtime_error("noisy baselines changed the height of the page");
    }
}
static void checkPrintedBorder() {
    for (double scale : {1., 2.}) {
        PageModel page(cv::Matx33d::eye(), {0, 0, 1}, 800. * scale, {500. * scale, 600. * scale}, 0,
                       0, 800. * scale);
        const cv::Size size{cvRound(1000 * scale), cvRound(1200 * scale)};
        detail::Edges edges;
        std::vector<Points> rows;
        for (double y : {-.35, -.10, .15, .37}) {
            Points row;
            for (int i = 0; i <= 20; ++i)
                row.push_back(page.forward({-.32 + .032 * i, y}));
            rows.push_back(std::move(row));
        }
        const std::vector<int> axes(rows.size(), 1);
        for (int i = 0; i <= 160; ++i) {
            const double t = i / 160.;
            edges["left"].push_back(page.forward({-.47, -.57 + 1.14 * t}));
            edges["right"].push_back(page.forward({.47, -.57 + 1.14 * t}));
            edges["top"].push_back(page.forward({-.47 + .94 * t, -.57}));
            edges["bottom"].push_back(page.forward({-.47 + .94 * t, .57}));
        }
        if (detail::refinePrintedBorder(page, edges, rows, axes, size))
            throw std::runtime_error("a straight frame changed the page");
        for (int i = 0; i <= 160; ++i) {
            const double bend = 8. * scale * std::pow(std::max(0., 1. - i / 38.), 2);
            edges["top"][i].y += bend;
            edges["right"][160 - i].x -= bend;
        }
        const auto fit = detail::refinePrintedBorder(page, edges, rows, axes, size);
        if (!fit || residual(*fit, rows) > .25 * scale ||
            residual(*fit, {edges["top"]}) >= .35 * residual(page, {edges["top"]}) ||
            std::abs(fit->inverse(edges["right"].back()).x - .47) > .003)
            throw std::runtime_error("a corner bent or shifted the interior text");
        edges.erase("left");
        if (detail::refinePrintedBorder(page, edges, rows, axes, size))
            throw std::runtime_error("an open frame changed the page");
    }
}
static void checkFrame(const PageModel &base) {
    Points top, bottom;
    for (int i = 0; i <= 50; ++i) {
        const double x = -.48 + .96 * i / 50.;
        const double edge = std::pow(2. * x, 4);
        top.push_back(base.forward({x, -.55 + .017 * edge}));
        bottom.push_back(base.forward({x, .55 - .015 * edge}));
    }
    const auto framed = refineFrameAlignment(base, top, bottom, {}, {1000, 1200});
    if (residual(framed, {top, bottom}) >= .4 * residual(base, {top, bottom}))
        throw std::runtime_error("a paired border remained bent");
    if (refineFrameAlignment(base, bottom, top, {}, {1000, 1200}).diagnostics != base.diagnostics)
        throw std::runtime_error("reversed border rows changed the fit");
    for (auto &p : top)
        p.y = 160.;
    for (auto &p : bottom)
        p.y = 1040.;
    if (refineFrameAlignment(base, top, bottom, {}, {1000, 1200}).diagnostics != base.diagnostics)
        throw std::runtime_error("a straight frame changed the fit");
}
static void checkOrnamentSpacing(const PageModel &base) {
    Points top, bottom, uniform;
    for (int i = 0; i <= 48; ++i) {
        const double u = i / 48.;
        const double x = .9 * (u - .5);
        const double d = std::pow(std::max(0., 1. - 3. * u), 2);
        top.push_back(base.forward({x + .047 * d, -.54 + .020 * d}));
        bottom.push_back(base.forward({x + .047 * d, .54 - .021 * d}));
        uniform.push_back(base.forward({x, .54 - .021 * d}));
    }
    const auto model = refineFrameAlignment(base, top, bottom, {}, {1000, 1200});
    const auto row = model.inverse(top);
    const double ratio = (row[5].x - row[0].x) / (row[29].x - row[24].x);
    if (!model.diagnostics.contains("ornament_spacing") || ratio < .91 || ratio > 1.06)
        throw std::runtime_error("paired border spacing remained compressed");
    const auto mismatched = refineFrameAlignment(base, top, uniform, {}, {1000, 1200});
    if (mismatched.diagnostics.contains("ornament_spacing"))
        throw std::runtime_error("mismatched borders changed the page width");
}
static void checkRuledExamples(PageModel base) {
    base.music_bounds = {-.5, -.65, .5, .65};
    const cv::Size size{1000, 1200};
    cv::Mat page(size, CV_8U, cv::Scalar(246));
    const auto draw = [&](double skew, int count, bool straight_center) {
        page.setTo(246);
        for (int k = 0; k < count; ++k)
            for (int j = 0; j < 2; ++j) {
                const double y = 350 + 370 * j + (k - 2) * 12;
                const int offset = straight_center && k == 2 ? 0 : cvRound(skew);
                cv::line(page, {140, cvRound(y) - offset}, {860, cvRound(y) + offset}, 25, 2,
                         cv::LINE_AA);
            }
    };
    draw(0, 5, false);
    if (refineRuledExamples(base, page, {}))
        throw std::runtime_error("straight examples changed");
    draw(3, 3, false);
    if (refineRuledExamples(base, page, {}))
        throw std::runtime_error("unrelated rules changed the page");
    draw(3, 5, true);
    if (refineRuledExamples(base, page, {}))
        throw std::runtime_error("the middle line was ignored");
    draw(3, 5, false);
    const auto fit = refineRuledExamples(base, page, {});
    if (!fit || std::abs(fit->inverse({140., 347.}).y - fit->inverse({860., 353.}).y) > .002)
        throw std::runtime_error("music examples remained tilted");
}
static void checkPanel(PageModel base) {
    base.pixel_scale = base.focal = 1200.;
    base.principal = {700., 900.};
    base.music_bounds = {-.5, -.65, .5, .65};
    base.rebuild();
    cv::Mat page(1800, 1400, CV_8U, cv::Scalar(222));
    const auto pair = [&](double top, double bottom) {
        page.setTo(222);
        std::vector<Points> traces(2);
        for (int k = 0; k < 2; ++k) {
            auto &row = traces[k];
            for (int x = 370; x < 1030; ++x) {
                const double v = (x - 610.) / 420.;
                row.emplace_back(x, 590. + 210. * k + (k ? bottom : top) * v * v);
                if (row.size() > 1)
                    cv::line(page, row[row.size() - 2], row.back(), 25, 6, cv::LINE_AA);
            }
        }
        cv::line(page, traces[0].front(), traces[1].front(), 25, 6);
        cv::line(page, traces[0].back(), traces[1].back(), 25, 6);
        return traces;
    };
    cv::line(page, {370, 590}, {1030, 610}, 25, 6);
    cv::line(page, {370, 800}, {1030, 820}, 25, 6);
    cv::line(page, {370, 590}, {370, 800}, 25, 6);
    cv::line(page, {1030, 610}, {1030, 820}, 25, 6);
    if (refinePanelRules(base, page, {}, {}))
        throw std::runtime_error("a uniformly tilted panel changed the mesh");
    pair(0., 0.);
    if (refinePanelRules(base, page, {}, {}))
        throw std::runtime_error("straight inset lines affected the mesh");
    pair(12., -10.);
    if (refinePanelRules(base, page, {}, {}))
        throw std::runtime_error("opposing arcs were treated as paired lines");
    auto lines = pair(12., 10.);
    const auto fit = refinePanelRules(base, page, {}, {});
    if (!fit || residual(*fit, lines) >= .4 * residual(base, lines))
        throw std::runtime_error("paired inset lines were left bowed");
    page.colRange(340, 379).setTo(222);
    page.colRange(1022, 1060).setTo(222);
    if (refinePanelRules(base, page, {}, {}))
        throw std::runtime_error("unconnected arcs were treated as a closed panel");
    pair(12., 10.);
    auto straight = lines.front();
    for (auto &p : straight)
        p.y = 695.;
    if (refinePanelRules(base, page, {straight}, {1}))
        throw std::runtime_error("a paired inset changed an interior baseline");
    const auto border = [&](bool paired, bool sloped) {
        page.setTo(222);
        Points right;
        for (int x = 1060; x <= 1285; ++x) {
            const double u = (x - 1060) / 225.;
            right.emplace_back(x, 325. + (sloped ? 21. * u * u : 0.));
            if (x > 1060)
                cv::line(page, right[right.size() - 2], right.back(), 40, 21, cv::LINE_AA);
        }
        if (paired)
            cv::line(page, {115, 325}, {340, 325}, 40, 21, cv::LINE_AA);
        return right;
    };
    border(true, false);
    if (refinePanelRules(base, page, {}, {}))
        throw std::runtime_error("a straight divided border changed the projection");
    border(false, true);
    if (refinePanelRules(base, page, {}, {}))
        throw std::runtime_error("an isolated corner changed the projection");
    const auto right = border(true, true);
    const auto corrected = refinePanelRules(base, page, {}, {});
    if (!corrected || residual(*corrected, {right}) >= .4 * residual(base, {right}))
        throw std::runtime_error("the outer portion of a divided border remained bowed");
    page.setTo(222);
    Points ribbon;
    for (int x = 220; x <= 1250; ++x) {
        const double u = std::max(0., (x - 1080.) / 170.);
        ribbon.emplace_back(x, 395. + 13. * u * u);
        if (ribbon.size() < 2)
            continue;
        for (int offset : {-4, 0, 4}) {
            const cv::Point2d delta{0., static_cast<double>(offset)};
            cv::line(page, ribbon[ribbon.size() - 2] + delta, ribbon.back() + delta, 25, 1,
                     cv::LINE_AA);
        }
    }
    const auto ornament = refinePanelRules(base, page, {}, {});
    if (!ornament || residual(*ornament, {ribbon}) >= .5 * residual(base, {ribbon}))
        throw std::runtime_error("a curled ruled ornament remained bowed");
}

static void checkFold(PageModel base) {
    base.pixel_scale = base.focal = 3200.;
    base.principal = {2000., 2400.};
    base.music_bounds = {-.5, -.55, .5, .55};
    base.height_bounds = base.music_bounds;
    constexpr double pitch = .008;
    for (const int side : {-1, 1})
        for (const int shape : {0, 1, 2, 3, 4, 5}) {
            const bool curled = shape != 0;
            const auto depth = [=](double x) {
                const double t = std::max(0., 1. - (.5 - side * x) / (16. * pitch));
                return shape == 1 || shape == 2 || shape == 4 ? .022 * t * t * t * t : 0.;
            };
            base.height_grid = cv::Mat::zeros(8, 101, CV_64F);
            base.offset_grid = cv::Mat::zeros(8, 101, CV_64FC2);
            for (int i = 0; i < 8; ++i)
                for (int j = 0; j <= 100; ++j) {
                    const double y = 1.1 * (i / 7. - .5);
                    const double z = depth(j / 100. - .5);
                    base.offset_grid.at<cv::Vec2d>(i, j) = {0., -y * z / (1. + z)};
                }
            base.rebuild();
            const auto photo = [&](double x, double y) {
                const double extent = shape == 4 ? 2.8 : shape == 5 ? 1.6 : 7.;
                const double t = std::max(0., 1. - (.5 - side * x) / (extent * pitch));
                double bend = shape >= 2 && y < -.2 ? .32 * pitch * t * t : 0.;
                if (shape == 4)
                    bend = y < -.38 ? .56 * pitch * t * t : 0.;
                if (shape == 5)
                    bend = -.21 * y / .495 * pitch * t * t;
                return base.principal + cv::Point2d{x, y / (1. + depth(x)) + bend} * base.focal;
            };
            std::vector<StaffTrace> staves(12);
            cv::Mat image(4800, 4000, CV_8U, cv::Scalar(238));
            for (int i = 0; i < 12; ++i) {
                const double y = (i - 5.5) * .09;
                auto &s = staves[i];
                s.left = photo(-.5, y);
                s.right = photo(.5, y);
                for (int j = 0; j <= 125; ++j) {
                    const double x = -.5 + pitch * j;
                    s.x.push_back(photo(x, y).x);
                    s.y.emplace_back();
                    for (int k = 0; k < 5; ++k) {
                        const auto p = photo(x, y + (k - 2) * pitch);
                        s.y.back()[k] = p.y;
                        if (j)
                            cv::line(image, photo(x - pitch, y + (k - 2) * pitch), p, 28, 2);
                    }
                }
                for (double d : {4.45, 9., 15., 38., 51., 67., 72., 94.}) {
                    const double x = side * (.5 - pitch * d);
                    cv::ellipse(image, photo(x, y),
                                {d < 5. && shape != 3 && shape != 5 ? 13 : 17, 12}, 0., 0., 360.,
                                28, -1);
                }
                cv::ellipse(image, photo(-.488, y), {11, 12}, 0., 0., 360., 28, -1);
            }
            const auto fitted = refineStaffWidth(base, staves, image);
            if (bool(fitted) != curled)
                throw std::runtime_error(curled ? "fold remained uncorrected"
                                                : "flat sheet widened");
            if (!fitted)
                continue;
            const double x = side * (.5 - pitch * 4.);
            const auto a = fitted->inverse(photo(x, 0.));
            const auto b = fitted->inverse(photo(x + side * pitch, 0.));
            const auto c = fitted->inverse(photo(-.4 * side, 0.));
            const double width = std::abs(a.x - b.x) / pitch;
            const bool valid = shape == 3 || shape == 5 ? std::abs(width - 1.) < .005
                                                        : width >= 1.10 && width <= 1.34;
            if (!valid || std::abs(c.x + .4 * side) > .0001 ||
                refineStaffWidth(*fitted, staves, image))
                throw std::runtime_error("incorrect sheet length across fold");
            for (const double level : {-.495, .495}) {
                const auto end = fitted->inverse(photo(.499 * side, level));
                if (!(std::abs(end.y - level) < .09 * pitch))
                    throw std::runtime_error("staff at fold did not follow the page surface");
            }
        }
}

static void checkCorners(PageModel base) {
    base.pixel_scale = base.focal = 3200.;
    base.principal = {2000., 2400.};
    base.music_bounds = {-.5, -.55, .5, .55};
    base.height_bounds = base.music_bounds;
    base.height_grid = cv::Mat::zeros(8, 8, CV_64F);
    base.rebuild();
    std::vector<StaffTrace> staves(6);
    for (int i = 0; i < 6; ++i) {
        auto &staff = staves[i];
        for (int j = 0; j <= 200; ++j) {
            const double x = -.5 + j / 200.;
            staff.x.push_back(base.forward({x, 0.}).x);
            staff.y.emplace_back();
            for (int k = 0; k < 5; ++k)
                staff.y.back()[k] = base.forward({x, -.5 + .2 * i + .008 * (k - 2)}).y;
        }
    }
    const cv::Size size{4000, 4800};
    if (refineStaffAlignment(base, staves, size))
        throw std::runtime_error("straight staves changed the mesh");
    auto stretched = base;
    stretched.offset_grid = cv::Mat::zeros(8, 8, CV_64FC2);
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j)
            stretched.offset_grid.at<cv::Vec2d>(j, i) = {-.01 * (i / 7. - .5),
                                                         .011 * (j / 7. - .5)};
    stretched.rebuild();
    refineStaffAspect(stretched, staves);
    if (!(stretched.height_scale > 1.015 && stretched.height_scale < 1.02))
        throw std::runtime_error("directional stretch survived");
    stretched.height_scale = 1.05;
    refineStaffAspect(stretched, staves);
    if (stretched.height_scale != 1.05)
        throw std::runtime_error("aspect correction applied twice");
    refineStaffAspect(base, staves);
    if (base.height_scale != 1.)
        throw std::runtime_error("unchanged projection altered aspect");
    auto aligned = staves;
    for (int i = 0; i < 6; ++i) {
        aligned[i].left = base.forward({-.5, -.5 + .2 * i});
        aligned[i].right = base.forward({.5, -.5 + .2 * i});
    }
    const auto start = [](double y, double center) { return -.5 + .014 * (y - center); };
    const auto systems = [&](bool joined, bool straight) {
        cv::Mat sheet(size, CV_8U, cv::Scalar(223));
        for (double center : {-.4, 0., .4}) {
            const auto x = [&](double y) { return straight ? -.5 : start(y, center); };
            for (double level : {center - .1, center + .1})
                for (int k = -2; k <= 2; ++k) {
                    const double y = level + k * .008;
                    cv::line(sheet, base.forward({joined ? x(y) : -.475, y}), base.forward({.2, y}),
                             28, 2, cv::LINE_AA);
                }
            const double a = center - .116, b = center + .116;
            cv::line(sheet, base.forward({x(a), a}), base.forward({x(b), b}), 28, 4, cv::LINE_AA);
        }
        return sheet;
    };
    if (refineClosingBars(base, aligned, systems(false, false)) ||
        refineClosingBars(base, aligned, systems(true, true)))
        throw std::runtime_error("straight or disconnected systems changed the surface");
    auto spine = base;
    for (int j = 0; j < 45; ++j) {
        const auto p = base.forward({-.535, .025 * j - .55});
        spine.diagnostics["vertical_rules"][0]["points"].push_back({p.x, p.y});
    }
    spine.diagnostics["vertical_rules"][0]["kind"] = "binding";
    const auto longSystem = [&](bool joined) {
        cv::Mat sheet(size, CV_8U, cv::Scalar(223));
        const auto x = [](double y) { return -.5 + .002 * std::sin(12. * y); };
        for (int i = 0; i < 6; ++i)
            for (int k = -2; k <= 2; ++k) {
                const double y = -.5 + .2 * i + k * .008;
                cv::line(sheet, base.forward({joined ? x(y) : -.475, y}), base.forward({.2, y}), 28,
                         2, cv::LINE_AA);
            }
        for (int i = 0; i < 258; ++i) {
            const double y = -.516 + .004 * i;
            cv::line(sheet, base.forward({x(y), y}), base.forward({x(y + .004), y + .004}), 28,
                     std::abs(y - .13) < .034 ? 4 : 6, cv::LINE_AA);
        }
        return sheet;
    };
    const auto long_bar = refineClosingBars(spine, aligned, longSystem(true));
    if (!long_bar || !long_bar->diagnostics.contains("opening_bars") ||
        refineClosingBars(spine, aligned, longSystem(false)))
        throw std::runtime_error("a system bar with varying print weight needs aligned joins");
    for (int i = -50; i <= 50; ++i) {
        const double y = .01 * i;
        const auto p = long_bar->inverse(base.forward({-.5 + .002 * std::sin(12. * y), y}));
        if (std::abs(p.x + .5) * base.pixel_scale > 1.25)
            throw std::runtime_error("a long opening bar still bends");
    }
    auto bracket = spine;
    auto parallel = longSystem(true);
    const auto first = base.forward({-.493, -.516});
    const auto last = base.forward({-.493, .516});
    cv::line(parallel, first, last, 28, 2, cv::LINE_AA);
    bracket.diagnostics["vertical_rules"][1]["kind"] = "barline";
    for (int i = 0; i <= 100; ++i) {
        const auto p = first + (last - first) * (.01 * i);
        bracket.diagnostics["vertical_rules"][1]["points"].push_back({p.x, p.y});
    }
    if (refineClosingBars(bracket, aligned, parallel))
        throw std::runtime_error("a curved bracket displaced a straight system bar");
    const auto joined = systems(true, false);
    const auto upright = refineClosingBars(spine, aligned, joined);
    if (!upright || !upright->diagnostics.contains("opening_bars") ||
        refineClosingBars(*upright, aligned, joined))
        throw std::runtime_error("system bars must constrain the page exactly once");
    for (double center : {-.4, 0., .4}) {
        for (double y : {center - .111, center, center + .111}) {
            const auto measured = upright->inverse(base.forward({start(y, center), y}));
            if (std::abs(measured.x + .5) * base.pixel_scale > 1.25)
                throw std::runtime_error("a system bar still leans");
            for (double x : {-.535, 0., .5})
                if (cv::norm(upright->forward({x, y}) - base.forward({x, y})) > .1)
                    throw std::runtime_error("opening bars moved the binding or interior");
        }
    }
    for (int side : {-1, 1}) {
        const auto bend = [=](double y) { return .5 * side + .005 * std::sin(6. * y); };
        const auto page = [&](double factor, double extent) {
            cv::Mat sheet(size, CV_8U, cv::Scalar(220));
            for (int i = 0; i < 6; ++i) {
                const double y = -.5 + .2 * i;
                const auto point = [&](double v) {
                    return base.forward({.5 * side + factor * (bend(v) - .5 * side), v});
                };
                for (int k = -2; k <= 2; ++k) {
                    const auto level = y + k * .008;
                    cv::line(sheet, base.forward({0., level}), point(level), 24, 2, cv::LINE_AA);
                }
                cv::line(sheet, point(y - extent), point(y + extent), 24, 3, cv::LINE_AA);
            }
            return sheet;
        };
        if (refineClosingBars(base, aligned, page(0., .016)) ||
            refineClosingBars(base, aligned, page(1., .024)))
            throw std::runtime_error("unconfirmed closing bars moved the staff ends");
        if (side == 1) {
            const auto finalBars = [&](int first, double slope) {
                cv::Mat sheet(size, CV_8U, cv::Scalar(190));
                for (int j = first; j < 6; ++j) {
                    const double y = -.5 + .2 * j;
                    const auto at = [&](double v, double x) {
                        return base.forward({.5 + x + slope * (j == 5 ? v + .07 : 0.), y + v});
                    };
                    for (int k = -2; k <= 2; ++k)
                        cv::line(sheet, base.forward({0., y + k * .008}), at(k * .008, 0.), 26, 2,
                                 cv::LINE_AA);
                    for (const auto &[x, w] :
                         std::array<std::pair<double, int>, 2>{{{-.0026, 3}, {0., 7}}})
                        cv::line(sheet, at(-.016, x), at(.016, x), 26, w, cv::LINE_AA);
                }
                return sheet;
            };
            if (refineClosingBars(base, aligned, finalBars(4, .04)) ||
                refineClosingBars(base, aligned, finalBars(3, 0.)))
                throw std::runtime_error("insufficient or upright double bars changed the page");
            const auto last = refineClosingBars(base, aligned, finalBars(3, .04));
            if (!last || !last->diagnostics.contains("terminal_bars") ||
                refineClosingBars(*last, aligned, finalBars(3, .04)))
                throw std::runtime_error("double bars did not constrain the closing system once");
        }
        const auto curved = page(1., .016);
        auto bound = base;
        Points binding;
        for (int j = 0; j < 45; ++j)
            binding.push_back(base.forward({side * .521, .025 * j - .55}));
        for (auto p : binding)
            bound.diagnostics["vertical_rules"][0]["points"].push_back({p.x, p.y});
        bound.diagnostics["vertical_rules"][0]["kind"] = "binding";
        auto backed = curved.clone();
        cv::line(backed, base.forward({side * .521, -.55}), base.forward({side * .521, .55}), 24, 3,
                 cv::LINE_AA);
        const auto constrained = refineClosingBars(bound, aligned, backed);
        if (!constrained)
            throw std::runtime_error("closing bar refinement failed at a bound edge");
        for (double y : {-.5, -.3, -.1, .1, .3, .5})
            if (cv::norm(constrained->forward({side * .521, y}) - base.forward({side * .521, y})) >
                .6)
                throw std::runtime_error("binding shifted with closing bars");
        for (double y : {-.5, -.3, -.1, .1, .3, .5})
            if (cv::norm(constrained->forward({bend(y), y}) - base.forward({bend(y), y})) > .4)
                throw std::runtime_error("closing bar center shifted at the binding");
        for (double y : {-.5, -.3, -.1, .1, .3, .5}) {
            const auto x = [&](double v) {
                return constrained->inverse(base.forward({bend(v), v})).x;
            };
            if (std::abs(x(y - .016) - x(y + .016)) * base.pixel_scale > .65)
                throw std::runtime_error("closing bar endpoints slope at the binding");
        }
        const auto corrected = refineClosingBars(base, aligned, curved);
        if (!corrected || refineClosingBars(*corrected, aligned, curved))
            throw std::runtime_error("closing bars must constrain the surface once");
        for (int i = 0; i < 6; ++i) {
            const double y = -.5 + .2 * i;
            const auto x = [&](double v) {
                return corrected->inverse(base.forward({bend(v), v})).x;
            };
            if (std::abs(x(y - .016) - x(y + .016)) * base.pixel_scale > 1.2 ||
                cv::norm(corrected->forward({0., y}) - base.forward({0., y})) > .05)
                throw std::runtime_error("closing bar or interior geometry moved unexpectedly");
        }
    }
    std::vector<Points> bars, vertical;
    for (int j = 0; j < 12; ++j) {
        const double x = -.44 + .08 * j;
        auto &row = bars.emplace_back();
        auto &clean = vertical.emplace_back();
        for (int i = 0; i < 32; ++i) {
            const double y = -.5 + i / 31.;
            clean.push_back(base.forward({x, y}));
            row.push_back(base.forward({x + .009 * y * (1 - 4 * x * x), y}));
        }
    }
    if (refineBarlines(base, vertical, aligned, size))
        throw std::runtime_error("vertical rules changed the page");
    const auto ruled = refineBarlines(base, bars, aligned, size);
    if (!ruled || std::abs(ruled->inverse(bars[5].front()).x + .04) > .001)
        throw std::runtime_error("the barlines are still inclined");
    bars.resize(5);
    if (refineBarlines(base, bars, aligned, size))
        throw std::runtime_error("too few barlines changed the page");
    if (refineStaffPitch(base, staves, size))
        throw std::runtime_error("equal staff heights changed the page");
    auto drift = base;
    drift.offset_grid = cv::Mat::zeros(8, 8, CV_64FC2);
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x)
            drift.offset_grid.at<cv::Vec2d>(y, x)[1] = .05 * std::pow((y - 3.5) * 1.1 / 7., 2);
    drift.rebuild();
    const auto levelled = refineStaffPitch(drift, staves, size);
    if (!levelled)
        throw std::runtime_error("uniform source staves retained their vertical drift");
    auto mixed = staves;
    for (auto &sample : mixed[2].y)
        for (auto &v : sample)
            v = sample[2] + .8 * (v - sample[2]);
    if (refineStaffPitch(drift, mixed, size))
        throw std::runtime_error("a smaller stave was used for registration");
    auto tilted = base;
    const double c = std::cos(.07), s = std::sin(.07);
    tilted.rotation = {1., 0., 0., 0., c, s, 0., -s, c};
    tilted.rebuild();
    std::vector<StaffTrace> score(12);
    for (int i = 0; i < 12; ++i) {
        const double y = -.44 + i * .08;
        auto &staff = score[i];
        staff.left = tilted.forward({-.5, y});
        staff.right = tilted.forward({.5, y});
        for (int j = 0; j <= 80; ++j) {
            const double x = -.5 + j / 80.;
            staff.x.push_back(tilted.forward({x, y}).x);
            staff.y.emplace_back();
            for (int k = 0; k < 5; ++k)
                staff.y.back()[k] = tilted.forward({x, y + .007 * (k - 2)}).y;
        }
    }
    if (refineStaffPitch(tilted, score, size))
        throw std::runtime_error("a correctly levelled tilted page changed");
    tilted.offset_grid = drift.offset_grid.clone();
    tilted.rebuild();
    const auto restored = refineStaffPitch(tilted, score, size);
    if (!restored || restored->diagnostics["staff_pitch"]["after"].get<double>() > .02)
        throw std::runtime_error("a tilted orchestral page retained vertical drift");
    if (restored->diagnostics["staff_pitch"].contains("horizontal_correction"))
        throw std::runtime_error("a purely vertical drift changed horizontal scale");
    auto wide = tilted;
    wide.offset_grid = tilted.offset_grid.clone();
    for (int y = 0; y < 8; ++y)
        wide.offset_grid.at<cv::Vec2d>(y, 0)[0] = .005;
    wide.rebuild();
    const auto narrow = refineStaffPitch(wide, score, size);
    if (!narrow || !narrow->diagnostics["staff_pitch"].contains("horizontal_correction"))
        throw std::runtime_error("an asymmetric stretch remained at the staff edge");
    auto bowed_score = score;
    for (auto &staff : bowed_score)
        for (std::size_t j = 0; j < staff.y.size(); ++j)
            staff.y[j][2] += 12. * std::sin(.04 * j);
    const auto bowed_fit = refineStaffPitch(wide, bowed_score, size);
    if (bowed_fit && bowed_fit->diagnostics["staff_pitch"].contains("horizontal_correction"))
        throw std::runtime_error("curved staves were used to infer perspective");
    for (auto &sample : score[3].y)
        for (auto &v : sample)
            v += 25.;
    if (refineStaffPitch(tilted, score, size))
        throw std::runtime_error("unequal spacing became a pitch guide");
    auto ripple = staves;
    std::vector<Points> centers;
    for (auto &staff : ripple) {
        auto &points = centers.emplace_back();
        for (std::size_t j = 0; j < staff.x.size(); ++j) {
            const double d = 4. * std::sin(j * .055) + 1.2 * std::cos(j * .11);
            for (int k : {0, 1, 3, 4})
                staff.y[j][k] += d;
            points.emplace_back(staff.x[j], staff.y[j][2] + d);
        }
    }
    if (refineStaffAlignment(base, ripple, size))
        throw std::runtime_error("a staff adjustment bent straight middle lines");
    for (std::size_t i = 0; i < ripple.size(); ++i)
        for (std::size_t j = 0; j < ripple[i].x.size(); ++j)
            ripple[i].y[j][2] = centers[i][j].y;
    const auto flatter = refineStaffAlignment(base, ripple, size);
    if (!flatter || residual(*flatter, centers) > .45 * residual(base, centers))
        throw std::runtime_error("supported staff ripples were left uncorrected");
    if (refineStaffCorners(base, staves, size))
        throw std::runtime_error("straight staff ends changed the mesh");
    const auto clean = staves;
    cv::Mat image(size, CV_8U, cv::Scalar(235));
    for (const auto &staff : staves)
        for (int k = 0; k < 5; ++k)
            for (std::size_t i = 1; i < staff.x.size(); ++i)
                cv::line(image, cv::Point2d(staff.x[i - 1], staff.y[i - 1][k]),
                         cv::Point2d(staff.x[i], staff.y[i][k]), cv::Scalar(35), 3);
    const auto observed = staffCornerErrors(base, clean, image);
    if (*std::min_element(observed.begin(), observed.end()) < 0. ||
        *std::max_element(observed.begin(), observed.end()) > .85)
        throw std::runtime_error("straight staff corners were not measured");
    if (refineObservedCorners(base, clean, image, true))
        throw std::runtime_error("straight staves produced a corner curve");
    if (refineStaffProfiles(base, clean, image))
        throw std::runtime_error("a straight score acquired a residual deformation");
    const auto draw_bend = [&](std::vector<StaffTrace> &rows, bool interior) {
        cv::Mat paper(size, CV_8U, cv::Scalar(231));
        for (std::size_t i = 0; i < rows.size(); ++i) {
            auto &staff = rows[i];
            for (std::size_t j = 0; j < staff.x.size(); ++j) {
                const double u = std::max(0., 1. - j / 29.);
                const double amount = !interior ? 33. : (i == 2 || i == 3) ? 10. : 0.;
                for (int k = 0; k < 5; ++k) {
                    staff.y[j][k] -= amount * u * u;
                    if (j)
                        cv::line(paper, cv::Point2d(staff.x[j - 1], staff.y[j - 1][k]),
                                 cv::Point2d(staff.x[j], staff.y[j][k]), cv::Scalar(33), 3);
                }
            }
        }
        return paper;
    };
    auto curled = clean, dented = clean;
    const auto folded = draw_bend(curled, false);
    const auto middle = draw_bend(dented, true);
    const auto straightened = refineStaffProfiles(base, dented, middle);
    if (!straightened)
        throw std::runtime_error("straight corners masked a bend in the middle system");
    const auto ends = staffCornerErrors(*straightened, dented, middle);
    for (std::size_t i = 0; i < ends.size(); ++i)
        if (ends[i] < 0. || ends[i] > observed[i] + .45)
            throw std::runtime_error("a local staff correction shifted a straight corner");
    const auto supported = refineStaffProfiles(base, curled, folded);
    if (!supported || std::abs(supported->inverse({curled[0].x[1], curled[0].y[1][2]}).y + .5) >
                          2. / base.pixel_scale)
        throw std::runtime_error("a curled staff was mistaken for the adjacent line");
    auto split = curled;
    auto tail = split[2];
    tail.x.erase(tail.x.begin(), tail.x.begin() + 159);
    tail.y.erase(tail.y.begin(), tail.y.begin() + 159);
    split[2].x.resize(152);
    split[2].y.resize(152);
    split.insert(split.begin() + 3, tail);
    if (!refineStaffProfiles(base, split, folded))
        throw std::runtime_error("a staff split near its end lost the corner constraint");
    for (auto &sample : split[3].y)
        for (double &y : sample)
            y += .016 * base.pixel_scale;
    if (refineStaffProfiles(base, split, folded))
        throw std::runtime_error("an unrelated fragment was joined across a gap");
    if (refineStaffProfiles(base, clean, folded) || refineStaffProfiles(base, curled, image))
        throw std::runtime_error("unsupported staff curvature changed the projection");
    auto wave = image.clone();
    wave(cv::Rect(370, 700, 610, 200)).setTo(235);
    const auto curl = [&](int j, int k) {
        const double u = std::min(1., j / 22.);
        const double bend = (1. - u) * (1. - u) * (2. - 123. * u * u);
        return cv::Point2d(clean[0].x[j], clean[0].y[j][k] + bend);
    };
    for (int k = 0; k < 5; ++k)
        for (int j = 1; j < 38; ++j)
            cv::line(wave, curl(j - 1, k), curl(j, k), cv::Scalar(35), 3);
    const auto curved = refineObservedCorners(base, clean, wave, true);
    if (!curved || std::abs(curved->inverse(curl(11, 2)).y + .5) > 1.5 / base.pixel_scale ||
        staffCornerErrors(*curved, clean, wave)[0] > 1.5)
        throw std::runtime_error("an inflected corner remained bent");
    image(cv::Rect(3400, 3830, 450, 400)).setTo(235);
    if (staffCornerErrors(base, clean, image)[3] >= 0.)
        throw std::runtime_error("a missing staff corner contributed evidence");
    const auto bend = [&](int k) {
        for (int j = 0; j < 8; ++j)
            staves.back().y[200 - j][k] -= 4. * std::pow(1. - j / 8., 2);
    };
    for (int k : {0, 1, 3, 4})
        bend(k);
    if (refineStaffCorners(base, staves, size))
        throw std::runtime_error("a staff correction ignored the held-out center line");
    bend(2);
    const auto corrected = refineStaffCorners(base, staves, size);
    const cv::Point2d end{staves.back().x.back(), staves.back().y.back()[2]};
    if (!corrected || std::abs(corrected->inverse(end).y - .5) > 1. / base.pixel_scale)
        throw std::runtime_error("a supported corner did not straighten");
    if (refineObservedCorners(base, clean, image))
        throw std::runtime_error("straight ink or a missing corner changed the fit");
    for (int k = 0; k < 5; ++k)
        for (std::size_t j = 1; j < staves.back().x.size(); ++j) {
            const auto &last = staves.back();
            cv::line(image, cv::Point2d(last.x[j - 1], last.y[j - 1][k]),
                     cv::Point2d(last.x[j], last.y[j][k]), cv::Scalar(35), 3);
        }
    const auto checked = refineObservedCorners(base, clean, image);
    if (!checked || std::abs(checked->inverse(end).y - .5) > 1.35 / base.pixel_scale)
        throw std::runtime_error("the visible bent corner was not recovered");
}
static void checkStaffHeadings() {
    for (const int scale : {1400, 2300, 3800}) {
        PageModel base(cv::Matx33d::eye(), {0, 0, 1}, scale, {.72 * scale, .8 * scale}, 0., 0.,
                       scale);
        base.music_bounds = {-.45, -.5, .45, .55};
        const cv::Size size(cvRound(1.44 * scale), cvRound(1.6 * scale));
        const auto text = [&](double x, double y, double slope) {
            NonMusicLine line;
            line.level = false;
            for (int j = -5; j <= 5; ++j)
                line.points.push_back(base.forward(
                    {x + .018 * j, y + slope * .018 * j + .15 * std::sin(3. * j) / scale}));
            return line;
        };
        const auto title = text(0., -.68, 0.);
        const auto left = text(-.49, -.68, .013), right = text(.33, -.61, -.012);
        const auto foot = text(.1, .69, .016);
        const auto candidate = refineStaffHeadings(base, {left, title, right, foot}, size);
        if (!candidate)
            throw std::runtime_error("The side headings were excluded from a music page");
        for (const auto &line : {left, title, right, foot}) {
            auto p = candidate->inverse(line.points);
            if (std::abs(p.front().y - p.back().y) * scale > .65)
                throw std::runtime_error("A printed heading still slopes outside the music");
        }
        for (int i = -12; i <= 12; ++i)
            for (double y : {-.5, 0., .55}) {
                const cv::Point2d point{.037 * i, y};
                if (cv::norm(candidate->inverse(base.forward(point)) - point) * scale > .06)
                    throw std::runtime_error("A header moved the staves");
            }
        NonMusicLine heading;
        for (int j = -10; j <= 10; ++j)
            heading.points.push_back(base.forward({.036 * j, -.68}));
        const auto a = text(-.19, -.63, .012), b = text(.19, -.63, -.012);
        if (!refineStaffHeadings(base, {a, b}, size))
            throw std::runtime_error("Two consistent side headings were ignored");
        if (refineStaffHeadings(base, {heading, a, b}, size))
            throw std::runtime_error("A straight title bowed above two side headings");
        auto scattered = left;
        for (size_t j = 0; j < scattered.points.size(); ++j)
            scattered.points[j].y += j % 2 ? 6. : -6.;
        auto vertical = left;
        vertical.vertical = true;
        auto rule = left;
        rule.kind = NonMusicLine::Kind::rule;
        if (refineStaffHeadings(
                base, {title, vertical, rule, scattered, text(.1, .12, .016), text(0., -.6, .09)},
                size))
            throw std::runtime_error("An angled note or a line within the music changed the page");
    }
}

static void checkTitleRows(PageModel base) {
    base.pixel_scale = 2200.;
    std::vector<Points> rows;
    std::vector<int> axes;
    for (int i = 0; i < 16; ++i) {
        const double y = -.19 + i * .035;
        const double slope = i < 7 ? .037 : i == 7 ? .022 : i == 8 ? .009 : 0.;
        const double center = i < 8 ? .08 * (i % 2 ? 1 : -1) : 0.;
        auto &row = rows.emplace_back();
        axes.push_back(1);
        for (int j = -8; j <= 8; ++j) {
            const double x = center + j * (i < 8 ? .008 : .023);
            row.push_back(base.forward({x, y + slope * x}));
        }
    }
    for (double side : {-.5, .5}) {
        auto &line = rows.emplace_back();
        axes.push_back(0);
        for (int j = -18; j <= 18; ++j)
            line.push_back(base.forward({side, j * .032}));
    }
    const auto fit = refineDocumentAlignment(base, rows, axes, {1000, 1200});
    const auto tilt = [&](int i) {
        const auto row = fit.inverse(rows[i]);
        const auto v = row.back() - row.front();
        return std::abs(v.y / v.x);
    };
    if (tilt(1) > .007 || tilt(4) > .008 || tilt(12) > .003)
        throw std::runtime_error("the title and body were not independently aligned");
}

static void checkMixedDirections() {
    const cv::Scalar surround(45, 132, 192), stock(114, 136, 154);
    cv::Mat cover(1500, 1100, CV_8UC3, surround);
    cv::rectangle(cover, {120, 160}, {980, 1340}, stock, cv::FILLED);
    const double c = std::cos(.065), s = std::sin(.065);
    PageModel tilted(cv::Matx33d(c, -s, 0., s, c, 0., 0., 0., 1.), {0., 0., 1.}, 1500.,
                     {550., 750.}, 0., 0., 1500.);
    DocumentEvidence evidence;
    evidence.reference_boundary = "paper edges";
    for (int i = 0; i < 8; ++i) {
        const double slope = i < 3 ? 0. : -.085;
        Points row;
        for (int x = 245; x <= 845; x += 50) {
            const double y = 310. + i * 130. + (x - 550.) * slope;
            row.emplace_back(x, y);
            if (x == 245 || x == 845) {
                Points stem;
                for (int k = 0; k < 9; ++k)
                    stem.emplace_back(x + k * 6. * slope, y - k * 6.);
                evidence.reference_lines.push_back({"glyph_stem_" + std::to_string(x), 0, stem});
            }
        }
        evidence.text_baselines.push_back(row);
    }
    DocumentFit fit{tilted, evidence};
    detail::fitMixedDirections(fit, cover, {});
    if (fit.second.page_edges.size() != 4 || fit.second.text_baselines.size() != 3 ||
        std::abs(fit.first.rotation(0, 1)) > .005)
        throw std::runtime_error("inclined printing tilted a flat cover");
    fit = {tilted, evidence};
    for (auto &guide : fit.second.reference_lines)
        for (auto &p : guide.points)
            p.x = guide.points.front().x;
    detail::fitMixedDirections(fit, cover, {});
    if (!fit.second.page_edges.empty())
        throw std::runtime_error("inclined rows without matching stems replaced the print fit");
    fit = {tilted, evidence};
    cover.rowRange(0, 200).setTo(stock);
    detail::fitMixedDirections(fit, cover, {});
    if (!fit.second.page_edges.empty())
        throw std::runtime_error("a partial color outline overrode text geometry");
}

static void checkSparsePrint() {
    const double c = std::cos(.065), s = std::sin(.065);
    PageModel tilted(cv::Matx33d(c, -s, 0., s, c, 0., 0., 0., 1.), {0., 0., 1.}, 1800.,
                     {700., 900.}, 0., 0., 1400.);
    DocumentEvidence evidence;
    evidence.reference_boundary = "paper edges";
    for (int x = 50; x < 1350; x += 10)
        evidence.physical_page_edges["top"].emplace_back(x, 120.);
    evidence.page_edges = evidence.physical_page_edges;
    cv::Mat page(1800, 1400, CV_8UC3, cv::Scalar(160, 190, 220));
    for (int y : {400, 440, 480}) {
        Points row;
        for (int x = 400; x <= 600; x += 20) {
            row.emplace_back(x, y + (x - 400.) * .065);
            cv::putText(page, "X", row.back(), cv::FONT_HERSHEY_SIMPLEX, .7, {140, 40, 50}, 2);
        }
        evidence.text_baselines.push_back(row);
    }
    DocumentFit fit{tilted, evidence};
    detail::fitMixedDirections(fit, page, {});
    if (fit.first.diagnostics.contains("inclined_cluster_rows"))
        throw std::runtime_error("a single edge changed the tilt without printed evidence");
    cv::putText(page, "Printed in Great Britain", {350, 700}, cv::FONT_HERSHEY_SIMPLEX, 1.3,
                cv::Scalar::all(25), 3);
    detail::fitMixedDirections(fit, page, {});
    if (!fit.first.diagnostics.contains("inclined_cluster_rows") ||
        std::abs(fit.first.rotation(0, 1)) > .005)
        throw std::runtime_error("a small tilted stamp overruled the imprint and paper edge");
    for (auto &p : evidence.physical_page_edges["top"])
        p.y += .065 * p.x;
    evidence.page_edges = evidence.physical_page_edges;
    fit = {tilted, evidence};
    detail::fitMixedDirections(fit, page, {});
    if (fit.first.diagnostics.contains("inclined_cluster_rows"))
        throw std::runtime_error("an isolated heading overruled aligned text and paper");
}

int main() {
    checkSparsePrint();
    checkMixedDirections();
    PageModel base(cv::Matx33d::eye(), {0, 0, 1}, 800, {500, 600}, 0, 0, 800);
    checkScale(base);
    checkTitleRows(base);
    checkStaffHeadings();
    checkFrame(base);
    checkPrintedBorder();
    checkPanel(base);
    checkOrnamentSpacing(base);
    checkCorners(base);
    checkFold(base);
    checkRuledExamples(base);
    std::vector<Points> warped, straight;
    std::vector<int> axes;
    for (int row = 0; row < 16; ++row) {
        const double y = -.6 + 1.2 * row / 15.;
        Points a, b;
        for (int col = 0; col < 101; ++col) {
            const double x = -.48 + .96 * col / 100.;
            const double noise = .12 * std::sin(col * 2.3 + row * 3.7) / 800;
            a.push_back(base.forward({x, y + .025 * x + .065 * x * x * (1 + .6 * y) + noise}));
            b.push_back(base.forward({x, y + noise}));
        }
        warped.push_back(a);
        straight.push_back(b);
        axes.push_back(1);
    }
    const auto serial = tbb::task_arena(1).execute(
        [&] { return refineDocumentAlignment(base, warped, axes, {1000, 1200}); });
    const auto corrected = refineDocumentAlignment(base, warped, axes, {1000, 1200});
    if (serial.diagnostics != corrected.diagnostics ||
        serial.inverse(warped.front()) != corrected.inverse(warped.front()))
        throw std::runtime_error(
            "alignment candidate order or selected map depends on worker availability");
    const double before = residual(base, warped), after = residual(corrected, warped);
    std::cout << "curved text RMS " << before << " -> " << after << " px\n";
    if (!(before > 5 && after < .6)) {
        std::cerr << corrected.diagnostics.dump(2) << '\n';
        throw std::runtime_error("shared document field did not straighten curved text");
    }
    const auto preserved = refineDocumentAlignment(base, straight, axes, {1000, 1200});
    if (!preserved.offset_grid.empty() || residual(preserved, straight) > .15)
        throw std::runtime_error("nearly straight text acquired an unnecessary field");
    const auto sparse = refineDocumentAlignment(base, {warped.front()}, {1}, {1000, 1200});
    if (!sparse.offset_grid.empty())
        throw std::runtime_error("sparse text was overfitted");
    std::cout << "straight and sparse text preserved\n";
    PageModel relief = base;
    constexpr int knots = 12;
    relief.height_bounds = std::array<double, 4>{-.7, -.9, .7, .9};
    relief.height_grid = cv::Mat(knots, knots, CV_64F);
    relief.offset_grid = cv::Mat(knots, knots, CV_64FC2);
    for (int j = 0; j < knots; ++j)
        for (int i = 0; i < knots; ++i) {
            const double u = -.7 + 1.4 * i / (knots - 1), v = -.9 + 1.8 * j / (knots - 1);
            const double bump = std::exp(-std::pow((u - .55) / .08, 2));
            relief.height_grid.at<double>(j, i) = .03 * bump;
            relief.offset_grid.at<cv::Vec2d>(j, i) = {.02 * bump, .01 * bump * v};
        }
    relief.rebuild();
    std::vector<Points> text;
    for (int row = 0; row < 12; ++row) {
        const double y = -.4 + .8 * row / 11.;
        Points line;
        for (int col = 0; col < 61; ++col) {
            const double x = -.3 + .6 * col / 60.;
            line.push_back(relief.forward({x, y + .02 * x + .08 * x * x * (1 + .5 * y)}));
        }
        text.push_back(line);
    }
    const auto aligned =
        refineDocumentAlignment(relief, text, std::vector<int>(text.size(), 1), {1000, 1200});
    if (!aligned.diagnostics["document_line_alignment"].value("selected", false))
        throw std::runtime_error("the text beside a relief was not aligned");
    const auto bulge = [](const PageModel &model, double y) {
        const auto left = model.forward(cv::Point2d(.35, y)),
                   middle = model.forward(cv::Point2d(.55, y)),
                   right = model.forward(cv::Point2d(.7, y));
        return middle.x - left.x - (right.x - left.x) * (.2 / .35);
    };
    for (double y : {0., .3}) {
        std::cout << "relief beyond the text, row " << y << ": " << bulge(relief, y) << " -> "
                  << bulge(aligned, y) << " px\n";
        if (std::abs(bulge(aligned, y) - bulge(relief, y)) > .3)
            throw std::runtime_error("aligning the text lost the relief beyond it");
    }
    PageModel tilted(cv::Matx33d::eye(), {0, 0, 1}, 800, {500, 600}, 0, 0, 800, 0., 0., -.15);
    tilted.height_bounds = relief.height_bounds;
    tilted.height_grid = relief.height_grid;
    tilted.offset_grid = relief.offset_grid;
    tilted.rebuild();
    std::vector<Points> column;
    for (int row = 0; row < 24; ++row) {
        const double y = -.6 + 1.2 * row / 23.;
        Points line;
        for (int col = 0; col < 21; ++col) {
            const double x = -.05 + .1 * col / 20.;
            line.push_back(tilted.forward({x, y + .02 * x + 6 * x * x * (1 + .5 * y)}));
        }
        column.push_back(line);
    }
    const auto turned =
        refineDocumentAlignment(tilted, column, std::vector<int>(column.size(), 1), {1000, 1200});
    const auto &candidates = turned.diagnostics["document_line_alignment"]["candidates"];
    if (candidates.empty() ||
        !std::all_of(candidates.begin(), candidates.end(), [](const auto &candidate) {
            return candidate.contains("maximum_added_strain") &&
                   candidate["maximum_added_strain"].is_number() &&
                   std::isfinite(candidate["maximum_added_strain"].template get<double>());
        })) {
        std::cerr << turned.diagnostics.dump(2) << '\n';
        throw std::runtime_error("a tilted model's narrow column gave no finite alignment");
    }
    for (const auto &line : column)
        for (const auto &point : turned.inverse(line))
            if (!std::isfinite(point.x) || !std::isfinite(point.y))
                throw std::runtime_error("a tilted model's column of text lost its mapping");
    std::cout << "a tilted model's narrow column keeps its mapping\n";
}
