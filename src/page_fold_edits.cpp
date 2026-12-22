#include "pipeline_internal.hpp"
#include "fold_material.hpp"
#include "page_boundary.hpp"
#include "fold_bounds.hpp"
#include "sheet_fold.hpp"
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace dewarper {
namespace detail {
std::vector<cv::Point2d> mixedTextEnds(const PageModel &model) {
    std::vector<cv::Point2d> ends;
    const auto mixed = model.diagnostics.find("mixed_page");
    if (mixed != model.diagnostics.end() && mixed->contains("text_row_ends"))
        for (const auto &end : mixed->at("text_row_ends"))
            ends.emplace_back(end.at(0).get<double>(), end.at(1).get<double>());
    return ends;
}
std::vector<cv::Point> printOutline(const PageResult &page) {
    const auto &bounds = page.model.music_bounds;
    std::vector<cv::Point2d> flat;
    for (int k = 0; k < 16; ++k) {
        const double t = k / 16.;
        flat.emplace_back(bounds[0] + (bounds[2] - bounds[0]) * t, bounds[1]);
        flat.emplace_back(bounds[2], bounds[1] + (bounds[3] - bounds[1]) * t);
        flat.emplace_back(bounds[2] - (bounds[2] - bounds[0]) * t, bounds[3]);
        flat.emplace_back(bounds[0], bounds[3] - (bounds[3] - bounds[1]) * t);
    }
    std::vector<cv::Point> print;
    for (const auto &point : page.model.forward(flat))
        if (finite(point))
            print.emplace_back(cvRound(point.x), cvRound(point.y));
    if (print.size() >= 3) {
        std::vector<cv::Point> hull;
        cv::convexHull(print, hull);
        print = std::move(hull);
    }
    return print;
}

double distanceToPaperEdges(const PageResult &fit, cv::Point2d point) {
    double nearest = std::numeric_limits<double>::infinity();
    if (!fit.evidence)
        return nearest;
    for (const auto &[name, edge] : fit.evidence->physical_page_edges)
        for (std::size_t k = 1; k < edge.size(); ++k) {
            const cv::Point2d a = edge[k - 1], b = edge[k], ab = b - a;
            const double t = std::clamp((point - a).dot(ab) / std::max(1e-9, ab.dot(ab)), 0., 1.);
            nearest = std::min(nearest, cv::norm(point - (a + ab * t)));
        }
    return nearest;
}

std::vector<cv::Point> targetInkOutline(const PageResult &page,
                                        const std::vector<PageFold> &possible_folds,
                                        double near_fold) {
    std::vector<cv::Point> points;
    const auto append = [&](cv::Point2d point) {
        if (finite(point) && std::abs(point.x) < 1e7 && std::abs(point.y) < 1e7)
            points.emplace_back(cvRound(point.x), cvRound(point.y));
    };
    for (const auto &staff : page.staves) {
        for (std::size_t column = 0; column < std::min(staff.x.size(), staff.y.size()); ++column)
            for (const double y : staff.y[column])
                append({staff.x[column], y});
        if (staff.left)
            append(*staff.left);
        if (staff.right)
            append(*staff.right);
    }
    if (page.evidence) {
        const auto &evidence = *page.evidence;
        for (const auto &row : evidence.text_baselines)
            for (const auto &point : row)
                append(point);
        for (const auto &line : evidence.reference_lines) {
            std::size_t on_edge = 0, on_fold = 0;
            for (const auto &point : line.points) {
                on_edge += distanceToPaperEdges(page, point) < 12.;
                on_fold += std::any_of(
                    possible_folds.begin(), possible_folds.end(),
                    [&](const PageFold &fold) { return std::abs(fold.offset(point)) < near_fold; });
            }
            if (on_edge * 2 <= line.points.size() && on_fold * 2 <= line.points.size())
                for (const auto &point : line.points)
                    append(point);
        }
        if (evidence.reference_boundary == "printed border" ||
            evidence.reference_boundary == "text margins")
            for (const auto &[side, edge] : evidence.page_edges)
                for (const auto &point : edge)
                    append(point);
    }
    for (const auto &end : mixedTextEnds(page.model))
        append(end);
    if (points.size() < 3)
        return {};
    std::vector<cv::Point> outline;
    cv::convexHull(points, outline);
    return outline.size() >= 3 && cv::contourArea(outline) > 0. ? outline
                                                                : std::vector<cv::Point>{};
}

double foldColumn(const PageFold &fold, double y) {
    return -fold.offset(fold.vertical ? cv::Point2d(0., y) : cv::Point2d(y, 0.));
}
} // namespace detail

namespace {
using json = nlohmann::json;

std::vector<BoundingFold> automaticBounds(const Document &document, const PageResult &fit,
                                          const std::vector<PageFold> &found,
                                          const std::vector<cv::Point> &print, double clearance,
                                          json *diagnostics, const PipelineCallbacks &callbacks) {
    const FitCheckpoint checkpoint = [&] { detail::checkCancelled(callbacks); };
    std::vector<BoundingFold> result;
    cv::Mat gray;
    std::optional<PaperOutline> measured_sheet;
    bool measured_sheet_attempted = false;
    std::optional<std::size_t> seen_from;
    for (std::size_t index = 0; index < document.pages.size(); ++index)
        if (&document.pages[index] == &fit)
            seen_from = index;
    const bool assessed_blank = detail::assessedBlank(fit, document).value_or(false);
    const bool passthrough_leaf =
        document.pages.size() == 2 && fit.model.diagnostics.value("mode", "") == "passthrough";
    const bool blank_reference = print.empty() && (assessed_blank || passthrough_leaf);
    const auto blank = blank_reference ? detail::printOutline(fit) : std::vector<cv::Point>{};
    const cv::Size analysis = analysisSize(document);
    const bool artwork_reference = print.empty() && !blank_reference && fit.evidence &&
                                   fit.evidence->reference_boundary == "paper edges" &&
                                   !analysis.empty();
    std::vector<cv::Point> sheet_core;
    if (artwork_reference) {
        PageResult reference;
        reference.model = fit.model;
        const auto &bounds = fit.model.music_bounds;
        const double width = bounds[2] - bounds[0], height = bounds[3] - bounds[1];
        if (std::all_of(bounds.begin(), bounds.end(),
                        [](double value) { return std::isfinite(value); }) &&
            width > 0 && height > 0) {
            reference.model.music_bounds = {bounds[0] + .2 * width, bounds[1] + .2 * height,
                                            bounds[2] - .2 * width, bounds[3] - .2 * height};
            sheet_core = detail::printOutline(reference);
        }
    }
    const json region = fit.model.diagnostics.value("source_region", json());
    const auto dividingSide = [&](const PageFold &fold) {
        if (document.pages.size() != 2 || !region.is_array() || region.size() != 4 ||
            analysis.empty())
            return 0;
        const double column = detail::foldColumn(fold, (analysis.height - 1) / 2.),
                     tolerance = .02 * analysis.width;
        const double left = region[0].get<double>(), right = region[2].get<double>();
        if (right < analysis.width - 1 && std::abs(column - right) <= tolerance)
            return -1;
        if (left > 0 && std::abs(column - left) <= tolerance)
            return 1;
        return 0;
    };
    const int superseded =
        seen_from && document.options.boundary ? detail::facingSide(*seen_from) : 0;
    if (diagnostics)
        *diagnostics = json::array();
    for (const auto &fold : found) {
        detail::checkCancelled(callbacks);
        const int dividing = fold.vertical ? dividingSide(fold) : 0;
        const bool strong = detail::stronglyObservedFold(fold) || dividing;
        const bool uses_blank = blank.size() >= 3 && strong;
        const auto relation = detail::measureFoldPrint(fold, uses_blank ? blank : print, clearance);
        auto entry = detail::foldPrintDiagnostics(fold, relation);
        if (uses_blank)
            entry["ownership_reference"] =
                assessed_blank ? "assessed blank page region" : "region of a page passed through";
        int side = relation.page_side;
        if (side && !strong && fold.vertical) {
            const auto crosses = [&](const StaffTrace &staff) {
                const auto &end = side < 0 ? staff.right : staff.left;
                if (!end || side * fold.offset(*end) >= -.5 * staff.spacing())
                    return false;
                for (std::size_t i = 0; i < std::min(staff.x.size(), staff.y.size()); ++i)
                    if (side * fold.offset({staff.x[i], staff.y[i][2]}) > clearance)
                        return true;
                return false;
            };
            if (std::count_if(fit.staves.begin(), fit.staves.end(), crosses) >= 2) {
                side = 0;
                entry["bounds_page"] = false;
                entry["ownership_rejection"] = "unconfirmed fold crosses multiple target staves";
            }
        }
        if (!side && dividing) {
            side = dividing;
            entry["bounds_page"] = true;
            entry["ownership_evidence"] = "the fold the spread divides at";
        }
        if (!side && artwork_reference && sheet_core.size() >= 3 && strong) {
            if (!measured_sheet_attempted) {
                measured_sheet_attempted = true;
                std::vector<PageModel> other_pages;
                for (std::size_t other = 0; other < document.pages.size(); ++other)
                    if (&document.pages[other] != &fit)
                        other_pages.push_back(
                            seen_from ? detail::pageSeenFrom(document, *seen_from, other).model
                                      : document.pages[other].model);
                detail::checkCancelled(callbacks);
                try {
                    measured_sheet = detectPhysicalPage(analysisPixels(document), fit.model,
                                                        other_pages, checkpoint);
                } catch (const PaperAreaNotFound &) {
                }
                detail::checkCancelled(callbacks);
            }
            if (measured_sheet) {
                const auto sheet = detail::measureSheetFold(fold, *measured_sheet, sheet_core,
                                                            clearance, checkpoint);
                entry["measured_sheet"] = {{"reason", sheet.reason},
                                           {"core_coverage", sheet.core_coverage},
                                           {"observed_rows", sheet.observed_rows},
                                           {"matched_rows", sheet.matched_rows},
                                           {"longest_match", sheet.longest_match},
                                           {"opposite_pixels", sheet.opposite_pixels},
                                           {"tolerance_analysis_px", sheet.tolerance_analysis_px}};
                if (sheet.page_side) {
                    side = sheet.page_side;
                    entry["bounds_page"] = true;
                    entry["ownership_reference"] = "independently observed artwork sheet";
                }
            } else
                entry["measured_sheet"] = {{"reason", "no independently measured sheet"}};
        }
        if (!side && !uses_blank && relation.valid_geometry && print.size() >= 3 &&
            std::isfinite(clearance) && clearance > 0 && strong) {
            const double least = relation.least, most = relation.most;
            const int candidate_side =
                std::isfinite(least) && std::isfinite(most)
                    ? (least < -clearance && std::abs(most) <= clearance
                           ? -1
                           : (most > clearance && std::abs(least) <= clearance ? 1 : 0))
                    : 0;
            if (candidate_side) {
                if (gray.empty())
                    gray = grayPixels(document);
                json material;
                const bool supported =
                    detail::sustainedFoldMaterialStep(gray, fold, material, checkpoint);
                entry["material_corroboration"] = std::move(material);
                if (supported) {
                    side = candidate_side;
                    entry["bounds_page"] = true;
                    entry["ownership_evidence"] =
                        "observed fold with sustained cross-seam material step";
                }
            }
        }
        if (side && !uses_blank && !strong && (!document.gray.empty() || document.pixel_store)) {
            if (gray.empty())
                gray = grayPixels(document);
            json ridge;
            if (detail::narrowDarkRidgeOnPaper(gray, fold, ridge, checkpoint)) {
                json material;
                const bool supported =
                    detail::sustainedFoldMaterialStep(gray, fold, material, checkpoint);
                entry["material_corroboration"] = std::move(material);
                if (!supported) {
                    side = 0;
                    entry["bounds_page"] = false;
                    entry["ownership_rejection"] =
                        "ink-shaped ridge without independent fold evidence";
                }
            }
            entry["ink_ridge"] = std::move(ridge);
        }
        if (side && fold.vertical && !strong && !document.options.boundary &&
            document.pages.size() == 1 && fit.evidence &&
            fit.evidence->reference_boundary == "printed border") {
            const auto &lines = fit.evidence->reference_lines;
            const auto traced = [](const DocumentReferenceLine &line) {
                return line.points.size() >= 16 && line.name.rfind("traced_printed_rule_", 0) == 0;
            };
            const auto crossed = [&](const DocumentReferenceLine &vertical) {
                if (!traced(vertical) || vertical.orientation != 0 ||
                    std::abs(vertical.points.back().y - vertical.points.front().y) <
                        .4 * analysis.height)
                    return false;
                int outside = 0;
                for (const auto &p : vertical.points) {
                    const double d = -side * fold.offset(p);
                    outside += d > .003 * analysis.width && d < .07 * analysis.width;
                }
                if (outside < .75 * vertical.points.size())
                    return false;
                for (const auto &line : lines) {
                    if (!traced(line) || line.orientation != 1 ||
                        std::abs(line.points.back().x - line.points.front().x) <
                            .4 * analysis.width)
                        continue;
                    for (const auto &p : {line.points.front(), line.points.back()})
                        if (side * fold.offset(p) < 0 &&
                            std::min(cv::norm(p - vertical.points.front()),
                                     cv::norm(p - vertical.points.back())) < .025 * analysis.width)
                            return true;
                }
                return false;
            };
            const auto through_frame = [&] {
                const auto &edges = fit.evidence->page_edges;
                const auto outer = edges.find(side > 0 ? "left" : "right");
                if (edges.size() != 4 || outer == edges.end() || outer->second.size() < 24)
                    return false;
                const auto &points = outer->second;
                if (std::abs(points.back().y - points.front().y) < .4 * analysis.height)
                    return false;
                const auto beyond = [&](const auto &p) {
                    const double d = -side * fold.offset(p);
                    return d > .003 * analysis.width && d < .07 * analysis.width;
                };
                if (std::count_if(points.begin(), points.end(), beyond) < .75 * points.size())
                    return false;
                int crossings = 0;
                for (const auto *key : {"top", "bottom"}) {
                    const auto rule = edges.find(key);
                    if (rule == edges.end() || rule->second.size() < 24)
                        return false;
                    const auto &a = rule->second.front(), &b = rule->second.back();
                    if (std::abs(b.x - a.x) < .4 * analysis.width)
                        return false;
                    if ((beyond(a) || beyond(b)) && fold.offset(a) * fold.offset(b) < 0.) {
                        ++crossings;
                        continue;
                    }
                    const auto &tip = side > 0 ? a : b;
                    const auto &end =
                        std::abs(points.front().y - tip.y) < std::abs(points.back().y - tip.y)
                            ? points.front()
                            : points.back();
                    if (!beyond(end) || std::abs(end.x - tip.x) > .13 * analysis.width ||
                        std::abs(end.y - tip.y) > .035 * analysis.height)
                        return false;
                }
                return crossings > 0;
            };
            if (through_frame() || std::any_of(lines.begin(), lines.end(), crossed)) {
                side = 0;
                entry["bounds_page"] = false;
                entry["ownership_rejection"] = "intersects the corner of a printed border";
            }
        }
        const bool sheet = side && fold.vertical && document.pages.size() == 1 &&
                           !document.options.boundary && fit.evidence &&
                           fit.model.diagnostics.value("physical_rectangle_fallback", false);
        if (sheet) {
            for (const auto &line : fit.evidence->reference_lines) {
                if (line.orientation != 0 || line.name.rfind("dotted_frame_", 0) != 0 ||
                    line.points.size() < 16)
                    continue;
                const auto matching =
                    std::count_if(line.points.begin(), line.points.end(), [&](const auto &p) {
                        return std::abs(detail::foldColumn(fold, p.y) - p.x) <
                               .012 * analysis.width;
                    });
                if (matching >= .86 * line.points.size()) {
                    side = 0;
                    entry["bounds_page"] = false;
                    entry["ownership_rejection"] = "printed dashes along the frame";
                    break;
                }
            }
        }
        if (side && sheet && fit.evidence->text_baselines.empty() &&
            fit.evidence->reference_lines.size() >= 3) {
            const auto &edges = fit.evidence->physical_page_edges;
            const auto left = edges.find("left"), right = edges.find("right");
            if (left != edges.end() && right != edges.end() && !left->second.empty() &&
                !right->second.empty()) {
                const auto a = left->second[left->second.size() / 2];
                const auto b = right->second[right->second.size() / 2];
                const double width = b.x - a.x;
                const double x = detail::foldColumn(fold, .5 * (a.y + b.y));
                const bool at_left = std::abs(x - a.x) < .027 * width;
                const bool at_right = std::abs(x - b.x) < .027 * width;
                const double span = relation.most - relation.least;
                const auto outer = [&](const DocumentReferenceLine &line) {
                    if (line.orientation != 0 || line.points.size() < 12 ||
                        std::abs(line.points.front().y - line.points.back().y) <
                            .63 * analysis.height)
                        return false;
                    const double u = line.points[line.points.size() / 2].x;
                    const double d = side * (x - u);
                    return d > .035 * width && d < .108 * width &&
                           std::abs(u - (side > 0 ? a.x : b.x)) < .017 * width;
                };
                const auto &lines = fit.evidence->reference_lines;
                if (width > .6 * analysis.width && span > .68 * width &&
                    std::any_of(lines.begin(), lines.end(), outer)) {
                    side = 0;
                    entry["bounds_page"] = false;
                    entry["ownership_rejection"] = "parallel rule inside the measured sheet edge";
                } else if (width > .6 * analysis.width && (at_left || at_right)) {
                    if ((at_left ? side < 0 : side > 0) && span < .12 * width) {
                        side = -side;
                        entry["ownership_reference"] = "measured sheet beyond marginal rules";
                    } else if (!strong && span > .68 * width &&
                               std::min(x, analysis.width - x) < .05 * analysis.width) {
                        side = 0;
                        entry["bounds_page"] = false;
                        entry["ownership_rejection"] = "outer printed frame near the image edge";
                    }
                }
            }
        }
        if (side && side == superseded) {
            side = 0;
            entry["bounds_page"] = false;
            entry["ownership_rejection"] = "the page ends at the user's boundary";
        }
        if (side)
            result.push_back({fold, side, entry});
        if (diagnostics)
            diagnostics->push_back(std::move(entry));
    }
    return result;
}

int pageSide(const PageFold &fold, const PageResult &page, cv::Size analysis) {
    const auto print = detail::printOutline(page);
    const auto share = detail::measureFoldPrint(fold, print, 0.).shares;
    if (share[0] != share[1])
        return share[1] > share[0] ? 1 : -1;
    cv::Point2d middle(analysis.width / 2., analysis.height / 2.);
    if (print.size() >= 3) {
        const cv::Rect box = cv::boundingRect(print);
        middle = {box.x + box.width / 2., box.y + box.height / 2.};
    }
    return fold.offset(middle) > 0 ? 1 : -1;
}

BoundingFold userFold(std::vector<cv::Point2d> points, int page_side) {
    BoundingFold bound;
    bound.fold.points = std::move(points);
    bound.fold.support = 1.;
    bound.fold.diagnostics = {{"user", true}};
    bound.page_side = page_side;
    bound.diagnostics = {{"user", true}};
    return bound;
}

void validateFoldLine(const PageFold &fold) {
    if (!fold.vertical)
        return validateFoldLine(detail::transposed(fold));
    const auto &points = fold.points;
    if (points.size() < 2 || points.size() > kMaximumFoldPoints)
        throw Error("a page fold needs from 2 to 4096 points");
    for (std::size_t i = 0; i < points.size(); ++i)
        if (!detail::finite(points[i]) || (i && points[i].y < points[i - 1].y))
            throw Error("a page fold's points must be finite and run down the photograph");
    if (!(points.back().y > points.front().y))
        throw Error("a page fold must run some way down the photograph");
    const auto &handles = fold.editable_points;
    for (std::size_t i = 0; i < handles.size(); ++i)
        if (handles[i] == 0 || handles[i] >= points.size() - 1 ||
            points[handles[i]].y <= points.front().y || points[handles[i]].y >= points.back().y ||
            (i &&
             (handles[i] <= handles[i - 1] || points[handles[i]].y <= points[handles[i - 1]].y)))
            throw Error("page fold handles must be ordered interior points");
}

void validateFolds(const std::vector<BoundingFold> &folds) {
    if (folds.size() > kMaximumPageFolds)
        throw Error("a page can have at most eight folds");
    for (const auto &bound : folds) {
        if (!bound.fold.vertical)
            throw Error("a page fold must run down the photograph");
        validateFoldLine(bound.fold);
        if (bound.page_side != -1 && bound.page_side != 1)
            throw Error("a page lies on one side of its fold or the other");
    }
}

bool sameFolds(const std::vector<BoundingFold> &a, const std::vector<BoundingFold> &b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                      [](const BoundingFold &first, const BoundingFold &second) {
                          return first.page_side == second.page_side &&
                                 first.fold.vertical == second.fold.vertical &&
                                 first.fold.points == second.fold.points &&
                                 first.fold.editable_points == second.fold.editable_points;
                      });
}

struct FoldSheet {
    const Document &document;
    std::size_t page;
    bool turned;

    cv::Size size() const {
        const auto size = analysisSize(document);
        return turned ? cv::Size(size.height, size.width) : size;
    }
    cv::Point2d at(cv::Point2d position) const {
        const auto point = detail::preparedProjection(document, page)->forward(position);
        if (!detail::finite(point))
            throw Error("the point is not on the photograph");
        return turned ? cv::Point2d(point.y, point.x) : point;
    }
};

std::vector<BoundingFold> ownFolds(const Document &document, std::size_t page,
                                   const PipelineCallbacks &callbacks = {}) {
    const auto &fit = document.pages.at(page);
    return fit.folds ? *fit.folds : automaticPageFolds(document, page, callbacks);
}

template <typename Edit>
void editFold(Document &document, std::size_t page, std::size_t fold, const Edit &edit,
              bool moves = true) {
    auto shown = shownPageFolds(document, page);
    if (fold >= shown.folds.size())
        throw std::invalid_argument("the page has no such fold");
    auto &bound = shown.folds[fold];
    const FoldSheet sheet{document, page, !bound.fold.vertical};
    auto line = sheet.turned ? detail::transposed(bound.fold) : bound.fold;
    edit(line, sheet);
    if (sheet.turned)
        line = detail::transposed(line);
    if (shown.boundary == fold) {
        validateFoldLine(line);
        setPagesChoice(document.options, kManualPages, detail::boundaryAt(document, line));
        return;
    }
    bound = userFold(line.points,
                     moves ? pageSide(line, document.pages.at(page), analysisSize(document))
                           : bound.page_side);
    bound.fold.editable_points = std::move(line.editable_points);
    shown.folds.resize(shown.own);
    setPageFolds(document, page, std::move(shown.folds));
}

std::pair<std::size_t, std::size_t> handleNeighbours(const PageFold &fold, std::size_t point) {
    const auto &handles = fold.editable_points;
    const auto found = std::lower_bound(handles.begin(), handles.end(), point);
    if (found == handles.end() || *found != point)
        throw std::invalid_argument("the page fold has no such control point");
    return {found == handles.begin() ? 0 : *std::prev(found),
            std::next(found) == handles.end() ? fold.points.size() - 1 : *std::next(found)};
}

void straightenBetween(PageFold &fold, std::size_t first, std::size_t last) {
    const auto a = fold.points[first], b = fold.points[last];
    for (std::size_t i = first + 1; i < last; ++i)
        fold.points[i].x = a.x + (b.x - a.x) * (fold.points[i].y - a.y) / (b.y - a.y);
}
} // namespace

std::vector<BoundingFold> automaticPageFolds(const Document &document, std::size_t page,
                                             const PipelineCallbacks &callbacks) {
    detail::checkCancelled(callbacks);
    const auto &fit = document.pages.at(page);
    const auto found = detail::foundPageFolds(document);
    detail::checkCancelled(callbacks);
    const int width = analysisSize(document).width;
    return automaticBounds(document, fit, *found,
                           detail::targetInkOutline(fit, *found, .01 * width), .005 * width,
                           nullptr, callbacks);
}

std::vector<BoundingFold> pageFolds(const Document &document, std::size_t page,
                                    const PipelineCallbacks &callbacks) {
    auto folds = ownFolds(document, page, callbacks);
    if (auto boundary = detail::userBoundary(document, page))
        folds.push_back(std::move(*boundary));
    return folds;
}

ShownFolds shownPageFolds(const Document &document, std::size_t page,
                          const PipelineCallbacks &callbacks) {
    ShownFolds shown;
    shown.folds = pageFolds(document, page, callbacks);
    shown.own = shown.folds.size();
    if (detail::userBoundary(document, page)) {
        shown.boundary = --shown.own;
        return shown;
    }
    shown.boundary = detail::dividingFold(document, page, shown.folds);
    if (document.pages.size() == 2 && !shown.boundary && !document.pages[page].folds) {
        shown.boundary = shown.own;
        shown.folds.push_back(
            {detail::meetingLine(document, page), detail::facingSide(page), json::object()});
    }
    return shown;
}

std::vector<BoundingFold> boundingFolds(const Document &document, std::size_t page,
                                        const std::vector<PageFold> &found,
                                        const std::vector<cv::Point> &print, double clearance,
                                        json *diagnostics, const PipelineCallbacks &callbacks) {
    const auto &fit = document.pages.at(page);
    const auto placed = [&](const BoundingFold &bound) {
        if (diagnostics)
            diagnostics->push_back({{"user", true},
                                    {"points", bound.fold.points.size()},
                                    {"x", bound.fold.points[bound.fold.points.size() / 2].x},
                                    {"page_side", bound.page_side},
                                    {"bounds_page", true}});
    };
    std::vector<BoundingFold> folds;
    if (fit.folds) {
        folds = *fit.folds;
        if (diagnostics)
            *diagnostics = json::array();
        std::for_each(folds.begin(), folds.end(), placed);
    } else
        folds = automaticBounds(document, fit, found, print, clearance, diagnostics, callbacks);
    if (auto boundary = detail::userBoundary(document, page)) {
        placed(*boundary);
        folds.push_back(std::move(*boundary));
    }
    return folds;
}

void setPageFolds(Document &document, std::size_t page,
                  std::optional<std::vector<BoundingFold>> folds) {
    auto &fit = document.pages.at(page);
    if (folds)
        validateFolds(*folds);
    fit.folds = std::move(folds);
}

void addPageFold(Document &document, std::size_t page, cv::Point2d position) {
    const auto &fit = document.pages.at(page);
    auto folds = ownFolds(document, page);
    const FoldSheet sheet{document, page, false};
    const auto size = sheet.size();
    const double x = std::clamp(sheet.at(position).x, 0., size.width - 1.);
    PageFold fold;
    fold.points = {{x, 0.}, {x, size.height - 1.}};
    folds.push_back(userFold(fold.points, pageSide(fold, fit, size)));
    setPageFolds(document, page, std::move(folds));
}

void movePageFold(Document &document, std::size_t page, std::size_t fold, cv::Point2d from,
                  cv::Point2d to) {
    editFold(document, page, fold, [&](PageFold &moved, const FoldSheet &sheet) {
        const auto grabbed = sheet.at(from), dropped = sheet.at(to);
        const auto size = sheet.size();
        double shift = moved.offset(dropped) - moved.offset(grabbed);
        const double middle = detail::foldColumn(moved, (size.height - 1.) / 2.) + shift;
        shift += std::clamp(middle, 0., size.width - 1.) - middle;
        for (auto &point : moved.points)
            point.x += shift;
    });
}

void tiltPageFold(Document &document, std::size_t page, std::size_t fold, cv::Point2d pivot,
                  cv::Point2d from, cv::Point2d to) {
    editFold(document, page, fold, [&](PageFold &tilted, const FoldSheet &sheet) {
        const auto fixed = sheet.at(pivot), grabbed = sheet.at(from), dropped = sheet.at(to);
        const double rise = dropped.y - fixed.y;
        if (std::abs(rise) < 1.)
            throw Error("a page fold tilts about a point above or below the one moved");
        const double lean = (tilted.offset(dropped) - tilted.offset(grabbed)) / rise;
        for (auto &point : tilted.points)
            point.x += lean * (point.y - fixed.y);
        const auto &first = tilted.points.front(), &last = tilted.points.back();
        if (std::abs(last.x - first.x) > std::abs(last.y - first.y))
            throw Error("a page fold must run down the photograph, within 45 degrees");
    });
}

void addPageFoldPoint(Document &document, std::size_t page, std::size_t fold,
                      cv::Point2d position) {
    const auto add = [&](PageFold &line, const FoldSheet &sheet) {
        const double y = sheet.at(position).y;
        if (y <= line.points.front().y || y >= line.points.back().y)
            throw Error("a page fold control point must lie between its ends");
        const double x = detail::foldColumn(line, y);
        const auto next =
            std::lower_bound(line.points.begin(), line.points.end(), y,
                             [](const auto &point, double value) { return point.y < value; });
        const auto index = static_cast<std::size_t>(next - line.points.begin());
        if (std::abs(next->y - y) > 1e-9) {
            if (line.points.size() == kMaximumFoldPoints)
                throw Error("a page fold can have at most 4096 points");
            line.points.insert(next, {x, y});
            for (auto &handle : line.editable_points)
                if (handle >= index)
                    ++handle;
        }
        const auto handle =
            std::lower_bound(line.editable_points.begin(), line.editable_points.end(), index);
        if (handle == line.editable_points.end() || *handle != index)
            line.editable_points.insert(handle, index);
    };
    editFold(document, page, fold, add, false);
}

void movePageFoldPoint(Document &document, std::size_t page, std::size_t fold, std::size_t point,
                       cv::Point2d position) {
    editFold(document, page, fold, [&](PageFold &line, const FoldSheet &sheet) {
        const auto [first, last] = handleNeighbours(line, point);
        const auto a = line.points[first], b = line.points[last], original = line.points[point];
        if (!(original.y > a.y && original.y < b.y))
            throw std::invalid_argument(
                "a page fold control point needs room between its neighbors");
        auto target = sheet.at(position);
        const double gap = std::min(1., (b.y - a.y) / 4.);
        target.y = std::clamp(target.y, a.y + gap, b.y - gap);
        target.x = std::clamp(target.x, 0., sheet.size().width - 1.);
        const auto shift = target - original;
        for (std::size_t i = first + 1; i < last; ++i) {
            const auto y = line.points[i].y;
            const double weight =
                i <= point ? (y - a.y) / (original.y - a.y) : (b.y - y) / (b.y - original.y);
            line.points[i] += shift * weight;
        }
    });
}

void removePageFoldPoint(Document &document, std::size_t page, std::size_t fold,
                         std::size_t point) {
    editFold(document, page, fold, [&](PageFold &line, const FoldSheet &) {
        const auto [first, last] = handleNeighbours(line, point);
        straightenBetween(line, first, last);
        line.points.erase(line.points.begin() + static_cast<std::ptrdiff_t>(point));
        auto &handles = line.editable_points;
        handles.erase(std::lower_bound(handles.begin(), handles.end(), point));
        for (auto &handle : handles)
            if (handle > point)
                --handle;
    });
}

void straightenPageFold(Document &document, std::size_t page, std::size_t fold) {
    editFold(document, page, fold, [](PageFold &line, const FoldSheet &) {
        line.points = {line.points.front(), line.points.back()};
        line.editable_points.clear();
    });
}

std::vector<std::vector<std::pair<std::size_t, cv::Point2d>>>
pageFoldControlPoints(const Document &document, std::size_t page,
                      const std::vector<BoundingFold> &folds) {
    const auto projection = detail::preparedProjection(document, page);
    std::vector<std::vector<std::pair<std::size_t, cv::Point2d>>> handles;
    for (const auto &bound : folds) {
        std::vector<cv::Point2d> source;
        for (auto index : bound.fold.editable_points)
            source.push_back(bound.fold.points.at(index));
        const auto mapped = projection->inverse(source);
        auto &shown = handles.emplace_back();
        for (std::size_t i = 0; i < mapped.size(); ++i)
            if (detail::finite(mapped[i]))
                shown.emplace_back(bound.fold.editable_points[i], mapped[i]);
    }
    return handles;
}

void removePageFold(Document &document, std::size_t page, std::size_t fold) {
    auto folds = ownFolds(document, page);
    if (detail::userBoundary(document, page) && fold == folds.size())
        return setPagesChoice(document.options, 0);
    if (fold >= folds.size())
        throw std::invalid_argument("the page has no such fold");
    folds.erase(folds.begin() + static_cast<std::ptrdiff_t>(fold));
    setPageFolds(document, page, std::move(folds));
}

void splitPages(Document &document, std::size_t page, std::optional<cv::Point2d> position) {
    const auto size = analysisSize(document);
    const auto projection = detail::preparedProjection(document, page);
    const cv::Point2d middle((size.width - 1) / 2., (size.height - 1) / 2.);
    const auto at = position.value_or(projection->inverse(middle));
    const auto &bounds = document.pages.at(page).model.music_bounds;
    auto line = detail::uprightLine(middle.x, size);
    const auto through = projection->forward(at), top = projection->forward({at.x, bounds[1]}),
               bottom = projection->forward({at.x, bounds[3]});
    if (detail::finite(through) && detail::finite(top) && detail::finite(bottom) &&
        bottom.y - top.y > std::abs(bottom.x - top.x)) {
        const double lean = (bottom.x - top.x) / (bottom.y - top.y);
        for (auto &point : line.points)
            point.x = through.x + lean * (point.y - through.y);
    }
    setPagesChoice(document.options, kManualPages, detail::boundaryAt(document, line));
}

void removePageFolds(Document &document, std::size_t page) {
    setPageFolds(document, page, std::vector<BoundingFold>{});
}

void resetPageFolds(Document &document, std::size_t page) {
    setPageFolds(document, page, std::nullopt);
}

bool pageFoldsResettable(const Document &document, std::size_t page,
                         const PipelineCallbacks &callbacks) {
    const auto &fit = document.pages.at(page);
    return fit.folds && !sameFolds(*fit.folds, automaticPageFolds(document, page, callbacks));
}

std::vector<std::vector<cv::Point2d>> pageFoldLines(const Document &document, std::size_t page,
                                                    const std::vector<BoundingFold> &folds) {
    const auto projection = detail::preparedProjection(document, page);
    const auto size = analysisSize(document);
    std::vector<std::vector<cv::Point2d>> lines;
    for (const auto &bound : folds) {
        constexpr int kSamples = 97;
        const bool vertical = bound.fold.vertical;
        std::vector<double> heights;
        for (int k = 0; k < kSamples; ++k)
            heights.push_back(((vertical ? size.height : size.width) - 1.) * k / (kSamples - 1.));
        for (auto index : bound.fold.editable_points) {
            const auto &handle = bound.fold.points.at(index);
            heights.push_back(vertical ? handle.y : handle.x);
        }
        std::sort(heights.begin(), heights.end());
        heights.erase(std::unique(heights.begin(), heights.end()), heights.end());
        std::vector<cv::Point2d> samples;
        for (double y : heights) {
            const double x = detail::foldColumn(bound.fold, y);
            samples.push_back(vertical ? cv::Point2d(x, y) : cv::Point2d(y, x));
        }
        std::vector<cv::Point2d> line;
        for (const auto &point : projection->inverse(samples))
            if (detail::finite(point))
                line.push_back(point);
        lines.push_back(std::move(line));
    }
    return lines;
}
} // namespace dewarper
