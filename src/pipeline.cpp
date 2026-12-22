#include "alignment_fields.hpp"
#include "pipeline_internal.hpp"
#include "render_cache.hpp"
#include "layer_crop.hpp"
#include "crop_arbiter.hpp"
#include "dewarper/flat_page.hpp"
#include "dewarper/document_alignment.hpp"
#include "dewarper/page_folds.hpp"
#include "dewarper/layer_separation.hpp"
#include "dewarper/page_regions.hpp"
#include "fold_bounds.hpp"
#include "fold_material.hpp"
#include "page_boundary.hpp"
#include "page_support.hpp"
#include "page_visibility.hpp"
#include "paper_synthesis.hpp"
#include "parallel.hpp"
#include "source_pyramid.hpp"
#include "statistics.hpp"
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <mutex>
#include <numeric>
#include <type_traits>
#include <utility>

namespace dewarper {
namespace detail {
void checkCancelled(const PipelineCallbacks &callbacks) {
    if (callbacks.cancelled && callbacks.cancelled())
        throw OperationCancelled();
}
void progress(const PipelineCallbacks &callbacks, const Message &message) {
    checkCancelled(callbacks);
    if (callbacks.progress)
        callbacks.progress(message);
}
PipelineCallbacks serializedCallbacks(const PipelineCallbacks &callbacks, std::mutex &mutex) {
    PipelineCallbacks shared;
    shared.interactive = callbacks.interactive;
    if (callbacks.progress)
        shared.progress = [&](const Message &message) {
            std::lock_guard<std::mutex> lock(mutex);
            callbacks.progress(message);
        };
    if (callbacks.cancelled)
        shared.cancelled = [&] {
            std::lock_guard<std::mutex> lock(mutex);
            return callbacks.cancelled();
        };
    if (callbacks.warning)
        shared.warning = [&](const Message &message) {
            std::lock_guard<std::mutex> lock(mutex);
            callbacks.warning(message);
        };
    if (callbacks.note)
        shared.note = [&](const Message &message) {
            std::lock_guard<std::mutex> lock(mutex);
            callbacks.note(message);
        };
    return shared;
}
Options combinedOptions(const Document &document, const RenderOptions &render,
                        const fs::path &output, const fs::path &diagnostics) {
    Options options;
    static_cast<AnalysisOptions &>(options) = document.options;
    static_cast<RenderOptions &>(options) = render;
    options.input = document.source_path;
    options.output = output;
    options.diagnostics = diagnostics;
    return options;
}
void prepareAnalysis(Document &document) {
    if (document.options.analysis_size < 512)
        throw std::invalid_argument("analysis size must be at least 512");
    if (document.pixel_store) {
        document.image = sourceImage(document);
        document.pixel_store.reset();
    }
    document.analysis_scale =
        analysisScale(document.image.bgr.size(), document.options.analysis_size);
    analysisImages(document.image.bgr, document.analysis_scale, document.analysis_bgr,
                   document.gray);
}

namespace {
std::vector<NonMusicLine> pageLines(const cv::Mat &gray, const std::vector<StaffTrace> &staves,
                                    const std::vector<StaffTrace> &facing);
std::vector<std::vector<cv::Point2d>> levelRows(const std::vector<NonMusicLine> &lines);
bool flatterPage(const PageModel &model, const PageModel &candidate,
                 const std::vector<StaffTrace> &staves, const std::vector<NonMusicLine> &lines,
                 cv::Size image_size, json &diagnostics);
constexpr double kSteepBendRate = 12., kGentleBendRate = 3., kAskewSlope = .008;
constexpr double kAgreeingLines = 2., kStaffTolerance = .15, kEndTolerance = .3;
double lineAgreement(const PageModel &model, const PageModel &candidate,
                     const std::vector<NonMusicLine> &lines, cv::Size image_size);
double staffDeparture(const PageModel &model, const std::vector<StaffTrace> &staves);
std::vector<double> endDepartures(const PageModel &model, const std::vector<StaffTrace> &staves);
std::pair<PageModel, std::vector<NonMusicLine>>
musicFit(const cv::Mat &gray, const std::vector<StaffTrace> &staves, const AnalysisOptions &options,
         const PipelineCallbacks &callbacks, const std::vector<StaffTrace> &facing,
         bool detailed = false, std::optional<double> lens = std::nullopt) {
    const FitCheckpoint checkpoint = [&] { checkCancelled(callbacks); };
    std::vector<std::vector<cv::Point2d>> rules;
    json observations = json::array();
    std::vector<NonMusicLine> lines;
    if (options.crinkled != false) {
        std::vector<VerticalRule> vertical_rules;
        detail::parallelTasks(2, [&](int task) {
            if (task == 0)
                vertical_rules = detectVerticalRules(gray, staves);
            else
                lines = pageLines(gray, staves, facing);
        });
        for (const auto &rule : vertical_rules) {
            rules.push_back(rule.points);
            observations.push_back({{"points", points(rule.points)},
                                    {"confidence", rule.confidence},
                                    {"kind", rule.kind}});
        }
    }
    const auto level_rows = levelRows(lines);
    const auto conformed = [&](double bend_rate_limit) {
        auto model = fitPage(staves, gray.size(), options.crinkled, std::nullopt, std::nullopt,
                             checkpoint, bend_rate_limit, detailed, lens);
        if (options.crinkled == false)
            return model;
        if (!rules.empty())
            model = refinePageWithRules(model, staves, rules, gray.size(), options.crinkled,
                                        checkpoint, level_rows, detailed);
        model.diagnostics["vertical_rules"] = observations;
        if (!model.diagnostics.value("/vertical_rule_refinement/selected"_json_pointer, false) &&
            !model.diagnostics.value("planar_visibility_recovery", false))
            model = refinePageWithTextRows(model, staves, level_rows, gray.size(), options.crinkled,
                                           checkpoint, detailed);
        return model;
    };
    auto model = conformed(kSteepBendRate);
    if (std::abs(model.bend_rate) > kGentleBendRate) {
        json choice;
        std::optional<PageModel> gentle;
        try {
            gentle = conformed(kGentleBendRate);
        } catch (const Error &error) {
            choice["failure"] = error.message().english();
        }
        const bool selected = gentle &&
                              !gentle->diagnostics.value("planar_visibility_recovery", false) &&
                              flatterPage(model, *gentle, staves, lines, gray.size(), choice);
        if (selected)
            model = std::move(*gentle);
        choice["selected"] = selected;
        model.diagnostics["gentle_bend"] = std::move(choice);
    }
    if (staves.size() >= 4 && std::abs(model.bend_rate) >= kGentleBendRate) {
        std::vector<cv::Point2d> centers, margins;
        for (const auto &staff : staves) {
            if (staff.x.size() < 2 || staff.y.size() != staff.x.size())
                continue;
            const auto end = staff.x.size() - 1;
            const double reach = .15 * (staff.x.back() - staff.x.front());
            centers.emplace_back(staff.x[end / 2], staff.y[end / 2][2]);
            for (auto i : {std::size_t(0), end})
                for (double fraction : {.25, .5, .75, 1.})
                    margins.emplace_back(std::clamp(staff.x[i] + (i ? reach : -reach) * fraction,
                                                    0., gray.cols - 1.),
                                         staff.y[i][2]);
        }
        if (!centers.empty()) {
            const auto magnification = [&](const PageModel &surface) {
                const auto reference =
                    upperMedianOrZero(minimumStretches(surface, surface.inverse(centers)));
                auto local = minimumStretches(surface, surface.inverse(margins));
                std::sort(local.begin(), local.end());
                double least = local[local.size() / 20];
                if (facing.empty()) {
                    std::vector<cv::Point2d> corners;
                    for (double y : {0., gray.rows - 1.})
                        for (double x : {0., gray.cols - 1.})
                            corners.emplace_back(x, y);
                    for (double edge : minimumStretches(surface, surface.inverse(corners)))
                        least = std::min(least, edge);
                }
                return reference / std::max(1.e-6, least);
            };
            const double before = magnification(model);
            constexpr double kSinglePageStretch = 4.;
            if (before > (facing.empty() ? kSinglePageStretch : kEdgeOnSpread)) {
                json report = {{"before", before}};
                try {
                    auto candidate = conformed(.5);
                    const double after = magnification(candidate);
                    const bool selected =
                        after < .5 * before && staffDeparture(candidate, staves) < .005 &&
                        lineAgreement(model, candidate, lines, gray.size()) > -kAgreeingLines;
                    report["after"] = after;
                    report["selected"] = selected;
                    if (selected)
                        model = std::move(candidate);
                } catch (const Error &error) {
                    report["failure"] = error.message().english();
                }
                model.diagnostics["margin_stretch"] = std::move(report);
            }
        }
    }
    return {std::move(model), std::move(lines)};
}
std::optional<std::vector<StaffTrace>> firstTraced(std::vector<StaffTrace> staves) {
    bool any = false;
    for (auto &staff : staves) {
        if (const auto lost = std::exchange(staff.lost_left, std::nullopt)) {
            const auto followed = static_cast<std::ptrdiff_t>(lost->followed);
            staff.x.erase(staff.x.begin(), staff.x.begin() + followed);
            staff.y.erase(staff.y.begin(), staff.y.begin() + followed);
            staff.left = lost->end;
            any = true;
        }
        if (const auto lost = std::exchange(staff.lost_right, std::nullopt)) {
            staff.x.resize(staff.x.size() - lost->followed);
            staff.y.resize(staff.y.size() - lost->followed);
            staff.right = lost->end;
            any = true;
        }
    }
    return any ? std::optional(std::move(staves)) : std::nullopt;
}
std::vector<StaffTrace> tracedToEnds(std::vector<StaffTrace> staves) {
    for (auto &staff : staves) {
        auto reach = std::exchange(staff.reach, {});
        for (std::size_t i = 0; i < reach.x.size(); ++i) {
            const auto at = std::lower_bound(staff.x.begin(), staff.x.end(), reach.x[i]);
            staff.y.insert(staff.y.begin() + (at - staff.x.begin()), reach.y[i]);
            staff.x.insert(at, reach.x[i]);
        }
    }
    return staves;
}
std::vector<cv::Point2d> staffLine(const StaffTrace &staff, int line);
void checkBarPerspective(PageModel &model, const std::vector<StaffTrace> &staves, cv::Size image,
                         const AnalysisOptions &options, const PipelineCallbacks &callbacks,
                         std::optional<double> lens) {
    if (staves.size() < 6 || !model.diagnostics.contains("vertical_rules") ||
        model.diagnostics.at("vertical_rules").size() < 3 ||
        model.diagnostics.value("rejected_endpoint_count", 0u) < staves.size() / 2)
        return;
    std::vector<double> left, right, levels;
    for (const auto &s : staves) {
        if (s.x.size() < 12 || !std::isfinite(s.y[s.y.size() / 2][2]))
            continue;
        left.push_back(s.x.front());
        right.push_back(s.x.back());
        levels.push_back(s.y[s.y.size() / 2][2]);
    }
    if (levels.size() < 6)
        return;
    const double l = upperMedianOrZero(left), r = upperMedianOrZero(right);
    const double width = r - l, span = *std::max_element(levels.begin(), levels.end()) -
                                       *std::min_element(levels.begin(), levels.end());
    if (!(width > .52 * image.width && span > .5 * image.height))
        return;
    std::vector<std::vector<cv::Point2d>> bars;
    for (const auto &rule : model.diagnostics.at("vertical_rules")) {
        if (rule.at("kind") != "barline" || rule.at("points").size() < 40)
            continue;
        std::vector<cv::Point2d> points;
        for (const auto &p : rule.at("points"))
            points.emplace_back(p[0].get<double>(), p[1].get<double>());
        if (points.back().y - points.front().y < .72 * span)
            continue;
        const double x = points[points.size() / 2].x;
        if (x > l - .08 * width && x < r + .08 * width)
            bars.push_back(std::move(points));
    }
    if (bars.size() < 3)
        return;
    std::sort(bars.begin(), bars.end(),
              [](const auto &a, const auto &b) { return a[a.size() / 2].x < b[b.size() / 2].x; });
    const auto departure = [&](const PageModel &m, bool interior = false) {
        std::vector<double> errors;
        for (size_t i = interior; i < bars.size() - interior; ++i) {
            const auto &bar = bars[i];
            std::vector<double> x;
            for (const auto &p : m.inverse(bar)) {
                if (!finite(p))
                    return 1.;
                x.push_back(p.x);
            }
            errors.push_back(selectedInterpolatedQuantileOrZero(x, .90) -
                             selectedInterpolatedQuantileOrZero(x, .10));
        }
        return upperMedianOrZero(errors);
    };
    const double before = departure(model);
    if (!(before > .035 && before < .3))
        return;
    auto anchored = staves;
    for (int side : {0, 1}) {
        const auto &bar = side ? bars.back() : bars.front();
        if (std::abs(bar[bar.size() / 2].x - (side ? r : l)) > .10 * width)
            return;
        cv::Vec4f axis;
        cv::fitLine(std::vector<cv::Point2f>(bar.begin(), bar.end()), axis, cv::DIST_L1, 0., .01,
                    .01);
        if (std::abs(axis[1]) < .97)
            return;
        for (auto &s : anchored) {
            auto &end = side ? s.right : s.left;
            end.reset();
            if (s.x.size() < 12)
                continue;
            const auto row = staffLine(s, 2);
            if (row.empty())
                continue;
            const auto p = side ? row.back() : row.front();
            const double x = axis[2] + (p.y - axis[3]) * axis[0] / axis[1];
            if (std::abs(x - p.x) < .13 * width)
                end = cv::Point2d(x, p.y);
        }
    }
    try {
        const FitCheckpoint checkpoint = [&] { checkCancelled(callbacks); };
        auto trial = fitPage(anchored, image, options.crinkled, std::nullopt, std::nullopt,
                             checkpoint, kSteepBendRate, true, lens);
        const double after = departure(trial);
        if (after < .35 * before && departure(trial, true) < .5 * departure(model, true) &&
            staffDeparture(trial, staves) <= 1.05 * staffDeparture(model, staves) &&
            !trial.diagnostics.value("planar_visibility_recovery", false)) {
            trial.diagnostics["vertical_rules"] = model.diagnostics.at("vertical_rules");
            trial.diagnostics["bar_perspective"] = {{"before", before}, {"after", after}};
            model = std::move(trial);
        }
    } catch (const Error &error) {
        model.diagnostics["bar_perspective"] = {{"failure", error.message().english()}};
    }
}

PageResult fitMusicPage(const cv::Mat &gray, std::vector<StaffTrace> staves,
                        const AnalysisOptions &options, const PipelineCallbacks &callbacks,
                        const std::vector<StaffTrace> &facing = {},
                        std::optional<double> lens = std::nullopt) {
    progress(callbacks, pluralMessage("Fitting one 3D page surface from %zu staves…",
                                      "Fitting one 3D page surface from %zu staves…", staves.size(),
                                      staves.size()));
    auto traced = firstTraced(staves);
    auto [model, lines] =
        musicFit(gray, traced ? *traced : staves, options, callbacks, facing, false, lens);
    if (traced) {
        json choice;
        std::optional<PageModel> followed;
        try {
            followed = musicFit(gray, staves, options, callbacks, facing, false, lens).first;
        } catch (const Error &error) {
            choice["failure"] = error.message().english();
        }
        bool selected =
            followed && !followed->diagnostics.value("planar_visibility_recovery", false);
        if (selected) {
            const double agreement = lineAgreement(model, *followed, lines, gray.size()),
                         before = staffDeparture(model, staves),
                         after = staffDeparture(*followed, staves);
            choice.update({{"off_staff_gain", agreement},
                           {"staff_departure", before},
                           {"followed_staff_departure", after}});
            selected = after < (1. - kStaffTolerance) * before && agreement > -kAgreeingLines;
        }
        if (selected)
            model = std::move(*followed);
        else
            staves = std::move(*traced);
        choice["selected"] = selected;
        model.diagnostics["followed_lines"] = std::move(choice);
    }
    if (options.crinkled != false &&
        std::any_of(staves.begin(), staves.end(),
                    [](const StaffTrace &staff) { return !staff.reach.x.empty(); })) {
        auto reaching = tracedToEnds(staves);
        const auto before = endDepartures(model, reaching);
        const double ends_before =
            std::accumulate(before.begin(), before.end(), 0.) / before.size();
        json choice = {{"end_departure_px", ends_before}};
        std::optional<PageModel> detailed;
        if (ends_before > kEndTolerance)
            try {
                detailed = musicFit(gray, staves, options, callbacks, facing, true, lens).first;
            } catch (const Error &error) {
                choice["failure"] = error.message().english();
            }
        bool selected =
            detailed && !detailed->diagnostics.value("planar_visibility_recovery", false);
        if (selected) {
            const auto after = endDepartures(*detailed, reaching);
            const double agreement = lineAgreement(model, *detailed, lines, gray.size()),
                         page_before = staffDeparture(model, reaching),
                         page_after = staffDeparture(*detailed, reaching),
                         ends_after =
                             std::accumulate(after.begin(), after.end(), 0.) / after.size();
            double excess = 0.;
            for (std::size_t end = 0; end < before.size(); ++end)
                excess = std::max(excess, after[end] - std::max(before[end], ends_before));
            choice.update({{"off_staff_gain", agreement},
                           {"detailed_end_departure_px", ends_after},
                           {"worst_end_excess_px", excess},
                           {"staff_departure", page_before},
                           {"detailed_staff_departure", page_after}});
            selected = ends_before - ends_after > kEndTolerance &&
                       ends_after < (1. - kStaffTolerance) * ends_before &&
                       excess <= kEndTolerance && page_after <= page_before &&
                       agreement > -kAgreeingLines;
            if (selected) {
                if (const auto followed = model.diagnostics.find("followed_lines");
                    followed != model.diagnostics.end())
                    detailed->diagnostics["followed_lines"] = *followed;
                model = std::move(*detailed);
                staves = std::move(reaching);
            }
        }
        choice["selected"] = selected;
        model.diagnostics["traced_ends"] = std::move(choice);
    }
    if (options.crinkled != false) {
        if (facing.empty())
            checkBarPerspective(model, staves, gray.size(), options, callbacks, lens);
        if (auto candidate = refineStaffAlignment(model, staves, gray.size())) {
            const auto before = endDepartures(model, staves);
            const auto after = endDepartures(*candidate, staves);
            const double agreement = lineAgreement(model, *candidate, lines, gray.size());
            double loss = 0.;
            for (std::size_t i = 0; i < before.size(); ++i)
                loss = std::max(loss, after[i] - before[i]);
            if (loss < .45 && staffDeparture(*candidate, staves) < staffDeparture(model, staves) &&
                agreement > -kAgreeingLines) {
                candidate->diagnostics["staff_alignment"]["off_staff_gain"] = agreement;
                model = std::move(*candidate);
            }
        }
    }
    if (options.crinkled != false && model.diagnostics.contains("traced_ends")) {
        if (auto candidate = refineStaffCorners(model, staves, gray.size())) {
            const auto before = endDepartures(model, staves);
            const auto after = endDepartures(*candidate, staves);
            const double gain = std::accumulate(before.begin(), before.end(), 0.) -
                                std::accumulate(after.begin(), after.end(), 0.);
            double loss = 0.;
            for (std::size_t i = 0; i < before.size(); ++i)
                loss = std::max(loss, after[i] - before[i]);
            const double agreement = lineAgreement(model, *candidate, lines, gray.size());
            if (gain > kEndTolerance && loss < .2 && agreement > -kAgreeingLines &&
                staffDeparture(*candidate, staves) <= staffDeparture(model, staves)) {
                candidate->diagnostics["corner_alignment"]["off_staff_gain"] = agreement;
                candidate->diagnostics["corner_alignment"]["end_gain_px"] = gain;
                model = std::move(*candidate);
            }
        }
    }
    if (options.crinkled != false) {
        for (bool curved : {false, true}) {
            auto candidate = refineObservedCorners(model, staves, gray, curved);
            if (!candidate)
                continue;
            const auto before = endDepartures(model, staves);
            const auto after = endDepartures(*candidate, staves);
            double loss = 0.;
            for (std::size_t i = 0; i < before.size(); ++i)
                loss = std::max(loss, after[i] - before[i]);
            const double agreement = lineAgreement(model, *candidate, lines, gray.size());
            const double gain = std::accumulate(before.begin(), before.end(), 0.) -
                                std::accumulate(after.begin(), after.end(), 0.);
            if (agreement <= -kAgreeingLines)
                continue;
            auto &diagnostics = candidate->diagnostics["observed_corners"];
            const bool traced = gain > .1 && loss < .22;
            if (!traced) {
                if (gain < -.6 || loss > .65)
                    continue;
                const auto first = diagnostics.at("before_px").get<std::array<double, 4>>();
                const auto last = diagnostics.at("after_px").get<std::array<double, 4>>();
                bool supported = true;
                for (std::size_t i = 0; i < first.size(); ++i)
                    if (diagnostics.at("active")[i].get<bool>())
                        supported &= first[i] > 3.2 && last[i] < .34 * first[i];
                if (!supported)
                    continue;
            }
            if (staffDeparture(*candidate, staves) >
                staffDeparture(model, staves) * (traced ? 1.004 : .999))
                continue;
            diagnostics["end_gain_px"] = gain;
            diagnostics["off_staff_gain"] = agreement;
            model = std::move(*candidate);
            break;
        }
    }
    if (options.crinkled != false) {
        if (auto candidate = refineStaffProfiles(model, staves, gray)) {
            const double agreement = lineAgreement(model, *candidate, lines, gray.size());
            const double before = staffDeparture(model, staves);
            const double after = staffDeparture(*candidate, staves);
            if (agreement > -kAgreeingLines && after < .92 * before) {
                candidate->diagnostics["staff_profiles"]["off_staff_gain"] = agreement;
                model = std::move(*candidate);
            }
        }
    }
    if (options.crinkled != false) {
        for (double strength : {1., .68}) {
            auto corrected = refineStaffPitch(model, staves, gray.size(), strength);
            if (!corrected)
                break;
            const double agreement = lineAgreement(model, *corrected, lines, gray.size());
            const auto before = nonMusicFlatness(model, lines, gray.size());
            const auto after = nonMusicFlatness(*corrected, lines, gray.size());
            const double loss = (after.departure() - before.departure()) * model.pixel_scale;
            auto &test = corrected->diagnostics["staff_pitch"];
            test["off_staff_loss_px"] = loss;
            test["off_staff_gain"] = agreement;
            if (loss < .05 || (agreement > -kAgreeingLines && loss < .25)) {
                model = std::move(*corrected);
                break;
            }
            model.diagnostics["staff_pitch_rejected"] = test;
            if (loss > .45 || agreement < -2. * kAgreeingLines)
                break;
        }
    }
    if (options.crinkled != false && model.diagnostics.contains("vertical_rules")) {
        std::vector<std::vector<cv::Point2d>> bars;
        for (const auto &rule : model.diagnostics.at("vertical_rules")) {
            const auto &samples = rule.at("points");
            if (rule.at("kind") != "barline" || samples.size() < 16)
                continue;
            auto &row = bars.emplace_back();
            for (const auto &p : samples)
                row.emplace_back(p[0].get<double>(), p[1].get<double>());
        }
        if (auto candidate = refineBarlines(model, bars, staves, gray.size())) {
            const double agreement = lineAgreement(model, *candidate, lines, gray.size());
            if (agreement > -kAgreeingLines) {
                candidate->diagnostics["barline_alignment"]["off_staff_gain"] = agreement;
                model = std::move(*candidate);
            }
        }
    }
    if (options.crinkled != false) {
        if (auto corrected = refineStaffWidth(model, staves, gray)) {
            if (staffDeparture(*corrected, staves) <= 1.005 * staffDeparture(model, staves) &&
                lineAgreement(model, *corrected, lines, gray.size()) > -kAgreeingLines) {
                corrected->sampling_floor =
                    musicSampling(PageProjection(model), callbacks).conservative;
                model = std::move(*corrected);
            }
        }
        if (staves.size() >= 5 && staves.size() <= 64)
            model.diagnostics["staff_fold_checked"] = true;
        if (auto corrected = refineClosingBars(model, staves, gray)) {
            if (staffDeparture(*corrected, staves) <= 1.005 * staffDeparture(model, staves) &&
                lineAgreement(model, *corrected, lines, gray.size()) > -kAgreeingLines) {
                corrected->sampling_floor =
                    std::max(model.sampling_floor,
                             musicSampling(PageProjection(model), callbacks).conservative);
                model = std::move(*corrected);
            }
        }
        refineStaffAspect(model, staves);
        if (auto candidate = refineStaffHeadings(model, lines, gray.size())) {
            const auto before = endDepartures(model, staves);
            const auto after = endDepartures(*candidate, staves);
            double loss = 0.;
            for (size_t i = 0; i < before.size(); ++i)
                loss = std::max(loss, after[i] - before[i]);
            if (loss < .05 &&
                staffDeparture(*candidate, staves) <= 1.005 * staffDeparture(model, staves))
                model = std::move(*candidate);
        }
    }
    model.diagnostics["staff_corner_errors_px"] = staffCornerErrors(model, staves, gray);
    for (auto &staff : staves) {
        staff.lost_left = staff.lost_right = std::nullopt;
        staff.reach = {};
    }
    model.diagnostics["mode"] = "music";
    return {std::move(staves), std::move(model), std::nullopt, {}, std::nullopt, std::nullopt};
}

bool framedMusicInset(const DocumentEvidence &evidence, const std::vector<StaffTrace> &staves,
                      double staff_width) {
    if (evidence.reference_boundary != "printed border")
        return false;
    const auto &edges = evidence.page_edges;
    for (const auto *side : {"left", "right", "top", "bottom"})
        if (!edges.count(side) || edges.at(side).size() < 8)
            return false;
    std::vector<double> frame_left, frame_right;
    double minimum_y = std::numeric_limits<double>::infinity();
    double maximum_y = -std::numeric_limits<double>::infinity();
    for (const auto &[side, samples] : edges)
        for (const auto &point : samples) {
            if (side == "left")
                frame_left.push_back(point.x);
            if (side == "right")
                frame_right.push_back(point.x);
            minimum_y = std::min(minimum_y, point.y);
            maximum_y = std::max(maximum_y, point.y);
        }
    const double frame_start = upperMedianOrZero(frame_left);
    const double frame_end = upperMedianOrZero(frame_right);
    const double frame_width = frame_end - frame_start;
    const double horizontal_tolerance = frame_width * .08;
    const double vertical_tolerance = (maximum_y - minimum_y) * .04;
    bool contains_music = frame_width > staff_width * 1.65;
    std::vector<double> staff_centers;
    for (const auto &staff : staves) {
        staff_centers.push_back((staff.x.front() + staff.x.back()) * .5);
        for (std::size_t column = 0; column < staff.x.size(); ++column)
            for (const double y : staff.y[column])
                if (std::isfinite(y) &&
                    (staff.x[column] < frame_start - horizontal_tolerance ||
                     staff.x[column] > frame_end + horizontal_tolerance ||
                     y < minimum_y - vertical_tolerance || y > maximum_y + vertical_tolerance))
                    contains_music = false;
    }
    const double frame_center = (frame_start + frame_end) * .5;
    const bool off_center =
        std::abs(upperMedianOrZero(staff_centers) - frame_center) >= frame_width * .16;
    int left_column = 0, right_column = 0;
    for (const double center : staff_centers) {
        left_column += center < frame_center - staff_width * .35;
        right_column += center > frame_center + staff_width * .35;
    }
    const bool separate_columns = left_column >= 2 && right_column >= 2;
    return contains_music && (off_center || separate_columns);
}

class DocumentAlternative {
  public:
    DocumentAlternative(const cv::Mat &gray, std::optional<cv::Rect> region,
                        std::optional<bool> crinkled, TextScript script, FitCheckpoint checkpoint)
        : gray_(gray), region_(region), crinkled_(crinkled), script_(script),
          checkpoint_(std::move(checkpoint)) {}
    const DocumentFit *get() {
        if (!attempted_) {
            attempted_ = true;
            try {
                fit_ = region_ ? fitDocumentRegion(gray_, *region_, crinkled_, checkpoint_, script_)
                               : fitDocument(gray_, crinkled_, checkpoint_, script_);
            } catch (const OperationCancelled &) {
                throw;
            } catch (const std::runtime_error &) {
            }
        }
        return fit_ ? &*fit_ : nullptr;
    }
    PageResult result() const {
        return {{}, fit_->first, fit_->second, {}, std::nullopt, std::nullopt};
    }

  private:
    const cv::Mat &gray_;
    std::optional<cv::Rect> region_;
    std::optional<bool> crinkled_;
    TextScript script_;
    FitCheckpoint checkpoint_;
    bool attempted_ = false;
    std::optional<DocumentFit> fit_;
};

auto horizontalEnds(const std::vector<cv::Point2d> &points) {
    return std::minmax_element(points.begin(), points.end(),
                               [](const auto &a, const auto &b) { return a.x < b.x; });
}

double horizontalExtent(const std::vector<cv::Point2d> &points) {
    const auto [left, right] = horizontalEnds(points);
    return right->x - left->x;
}

std::optional<PageResult> fitDocumentAroundMusicInset(const cv::Mat &gray,
                                                      const std::vector<StaffTrace> &staves,
                                                      DocumentAlternative &alternative,
                                                      std::optional<cv::Rect> region) {
    if (staves.empty())
        return std::nullopt;
    std::vector<double> lefts, rights, widths;
    for (const auto &staff : staves) {
        lefts.push_back(staff.x.front());
        rights.push_back(staff.x.back());
        widths.push_back(staff.x.back() - staff.x.front());
    }
    const double staff_width = upperMedianOrZero(widths);
    const double page_width = region ? region->width : gray.cols;
    if (staff_width >= page_width * .48)
        return std::nullopt;
    const auto full_width = std::count_if(widths.begin(), widths.end(),
                                          [&](double width) { return width >= page_width * .55; });
    if (full_width >= 3 && full_width * 5 >= static_cast<int>(widths.size()))
        return std::nullopt;
    const auto *document = alternative.get();
    if (!document)
        return std::nullopt;
    const auto &evidence = document->second;
    bool wider_page = false;
    for (const auto *edges : {&evidence.page_edges, &evidence.physical_page_edges}) {
        if (!edges->count("left") || !edges->count("right"))
            continue;
        std::vector<double> left, right;
        for (const auto &point : edges->at("left"))
            left.push_back(point.x);
        for (const auto &point : edges->at("right"))
            right.push_back(point.x);
        if (!left.empty() && !right.empty() &&
            upperMedianOrZero(right) - upperMedianOrZero(left) > staff_width * 1.65)
            wider_page = true;
    }
    const double left = upperMedianOrZero(lefts), right = upperMedianOrZero(rights);
    int outside_rows = 0;
    for (const auto &row : evidence.text_baselines) {
        if (row.size() < 3)
            continue;
        if (horizontalExtent(row) > staff_width * 1.65)
            wider_page = true;
        if (std::any_of(row.begin(), row.end(), [&](const auto &point) {
                return point.x < left - staff_width * .1 || point.x > right + staff_width * .1;
            }))
            ++outside_rows;
    }
    const bool framed_inset = framedMusicInset(evidence, staves, staff_width);
    if ((!wider_page || outside_rows < 3) && !framed_inset)
        return std::nullopt;
    auto result = alternative.result();
    result.model.diagnostics["music_inset"] = true;
    result.model.diagnostics["music_inset_evidence"] =
        framed_inset ? "enclosing printed frame and inset placement" : "wider surrounding text";
    return result;
}

constexpr double kMixedPageTextShare = 1. / 3.;
constexpr double kDocumentFitRatio = .5, kDocumentFitImprovement = .002;

class StaffBand {
  public:
    explicit StaffBand(const StaffTrace &staff) : margin_(2 * staff.spacing()) {
        const double spacing = staff.spacing();
        for (std::size_t column = 0; column < staff.x.size(); ++column) {
            std::vector<double> tops, bottoms;
            for (int line = 0; line < 5; ++line)
                if (const double y = staff.y[column][line]; std::isfinite(y)) {
                    tops.push_back(y - line * spacing);
                    bottoms.push_back(y + (4 - line) * spacing);
                }
            if (tops.empty())
                continue;
            x_.push_back(staff.x[column]);
            top_.push_back(upperMedianOrZero(tops) - 3 * spacing);
            bottom_.push_back(upperMedianOrZero(bottoms) + 3 * spacing);
        }
    }
    bool contains(cv::Point2d point) const {
        if (x_.empty() || point.x < x_.front() - margin_ || point.x > x_.back() + margin_)
            return false;
        auto column =
            static_cast<std::size_t>(std::lower_bound(x_.begin(), x_.end(), point.x) - x_.begin());
        if (column == x_.size() || (column > 0 && point.x - x_[column - 1] < x_[column] - point.x))
            --column;
        return point.y >= top_[column] && point.y <= bottom_[column];
    }
    bool between(double top, double bottom) const {
        const auto middle = x_.size() / 2;
        return !x_.empty() && top < top_[middle] && bottom > bottom_[middle];
    }

  private:
    double margin_;
    std::vector<double> x_, top_, bottom_;
};

struct MixedContent {
    std::vector<std::vector<cv::Point2d>> text_rows;
    double music_area = 0., text_area = 0.;
    double textShare() const { return text_area > 0. ? text_area / (music_area + text_area) : 0.; }
};
MixedContent measureMixedContent(const cv::Mat &gray, const std::vector<StaffTrace> &staves,
                                 std::optional<cv::Rect> region) {
    MixedContent content;
    std::vector<StaffBand> bands;
    std::vector<double> spacings;
    for (const auto &staff : staves) {
        const double spacing = staff.spacing();
        if (spacing <= 0. || staff.x.size() < 2)
            continue;
        bands.emplace_back(staff);
        spacings.push_back(spacing);
        content.music_area += (staff.x.back() - staff.x.front()) * 8. * spacing;
    }
    const cv::Point2d offset = region ? cv::Point2d(region->x, region->y) : cv::Point2d();
    for (auto &row : detectTextRows(region ? gray(*region) : gray)) {
        std::size_t inside = 0;
        for (auto &point : row) {
            point += offset;
            inside += std::any_of(bands.begin(), bands.end(),
                                  [&](const auto &band) { return band.contains(point); });
        }
        if (inside * 2 < row.size())
            content.text_rows.push_back(std::move(row));
    }
    std::vector<double> heights, gaps;
    for (const auto &row : content.text_rows) {
        std::vector<double> ys;
        for (const auto &point : row)
            ys.push_back(point.y);
        heights.push_back(upperMedianOrZero(ys));
    }
    std::sort(heights.begin(), heights.end());
    for (std::size_t i = 1; i < heights.size(); ++i)
        if (heights[i] - heights[i - 1] >= 1. &&
            std::none_of(bands.begin(), bands.end(), [&](const StaffBand &band) {
                return band.between(heights[i - 1], heights[i]);
            }))
            gaps.push_back(heights[i] - heights[i - 1]);
    const double pitch = !gaps.empty()       ? upperMedianOrZero(gaps)
                         : !spacings.empty() ? 3. * upperMedianOrZero(spacings)
                                             : 0.;
    for (const auto &row : content.text_rows)
        content.text_area += horizontalExtent(row) * pitch;
    return content;
}

double lineDeparture(const PageModel &model, const std::vector<cv::Point2d> &line) {
    std::vector<double> xs, ys;
    for (const auto &flat : model.inverse(line))
        if (finite(flat)) {
            xs.push_back(flat.x);
            ys.push_back(flat.y);
        }
    if (xs.size() < 2 || xs.size() * 2 < line.size())
        return 1.;
    const auto [left, right] = std::minmax_element(xs.begin(), xs.end());
    const double length = *right - *left;
    if (!(length > 0.))
        return 1.;
    const double middle = sortedInterpolatedQuantileOrZero(ys, .5);
    for (double &y : ys)
        y = std::abs(y - middle);
    return std::min(1., sortedInterpolatedQuantileOrZero(ys, .9) / length);
}
class MeanDeparture {
  public:
    void add(const PageModel &model, const std::vector<cv::Point2d> &line) {
        if (line.size() < 2)
            return;
        const double length = horizontalExtent(line);
        sum_ += lineDeparture(model, line) * length;
        length_ += length;
    }
    double value() const { return length_ > 0. ? sum_ / length_ : 0.; }

  private:
    double sum_ = 0., length_ = 0.;
};
std::vector<cv::Point2d> staffLine(const StaffTrace &staff, int line) {
    std::vector<cv::Point2d> points;
    for (std::size_t column = 0; column < staff.x.size(); ++column)
        if (std::isfinite(staff.y[column][line]))
            points.emplace_back(staff.x[column], staff.y[column][line]);
    return points;
}
double staffDeparture(const PageModel &model, const std::vector<StaffTrace> &staves) {
    MeanDeparture music;
    for (const auto &staff : staves)
        for (int line = 0; line < 5; ++line)
            music.add(model, staffLine(staff, line));
    return music.value();
}
std::vector<double> endDepartures(const PageModel &model, const std::vector<StaffTrace> &staves) {
    std::vector<double> ends;
    for (const auto &staff : staves) {
        std::array<double, 2> sum{};
        std::array<std::size_t, 2> count{};
        for (int line = 0; line < 5; ++line) {
            std::vector<cv::Point2d> flat;
            for (const auto &point : model.inverse(staffLine(staff, line)))
                if (finite(point))
                    flat.push_back(point);
            if (flat.size() < 8)
                continue;
            const auto [left, right] = std::minmax_element(
                flat.begin(), flat.end(), [](const auto &a, const auto &b) { return a.x < b.x; });
            const double middle = (left->x + right->x) / 2, length = right->x - left->x;
            std::vector<double> level;
            for (const auto &point : flat)
                if (std::abs(point.x - middle) < .3 * length)
                    level.push_back(point.y);
            if (level.empty())
                continue;
            const double height = sortedInterpolatedQuantileOrZero(level, .5);
            for (const auto &point : flat)
                if (std::abs(point.x - middle) > .4 * length) {
                    sum[point.x > middle] += std::abs(point.y - height);
                    ++count[point.x > middle];
                }
        }
        for (const int side : {0, 1})
            ends.push_back(count[side] ? sum[side] / count[side] * model.pixel_scale : 0.);
    }
    return ends;
}
class Trend {
  public:
    explicit Trend(const std::vector<cv::Point2d> &points) {
        cv::fitLine(std::vector<cv::Point2f>(points.begin(), points.end()), line_, cv::DIST_L2, 0,
                    .01, .01);
    }
    double slope() const { return line_[1] / line_[0]; }
    double at(double x) const { return line_[3] + (x - line_[2]) * slope(); }

  private:
    cv::Vec4f line_;
};
bool askew(const std::vector<cv::Point2d> &row, const std::vector<StaffTrace> &staves) {
    if (row.size() < 4)
        return true;
    const auto [first, last] = horizontalEnds(row);
    std::vector<cv::Point2d> slopes;
    for (const auto &staff : staves) {
        const auto line = staffLine(staff, 2);
        if (line.size() < 8)
            continue;
        const double reach = std::max(last->x - first->x, 12. * staff.spacing()),
                     from = std::max(line.front().x, std::min(first->x, line.back().x - reach)),
                     to = std::max(from + reach, std::min(last->x, line.back().x));
        std::vector<cv::Point2d> beside;
        std::copy_if(line.begin(), line.end(), std::back_inserter(beside),
                     [&](const auto &point) { return point.x >= from && point.x <= to; });
        if (beside.size() >= 4)
            slopes.emplace_back(beside[beside.size() / 2].y, Trend(beside).slope());
    }
    if (slopes.size() < 3)
        return true;
    const Trend expected(slopes);
    std::vector<double> scatter;
    for (const auto &slope : slopes)
        scatter.push_back(std::abs(slope.y - expected.at(slope.x)));
    const double tolerance =
        std::max(kAskewSlope, 4. * 1.4826 * sortedInterpolatedQuantileOrZero(scatter, .5));
    return !(std::abs(Trend(row).slope() - expected.at(row[row.size() / 2].y)) <= tolerance);
}
double besideStaves(const std::vector<StaffTrace> &staves, double x) {
    double left = std::numeric_limits<double>::infinity(), right = -left;
    for (const auto &staff : staves)
        if (!staff.x.empty()) {
            left = std::min(left, staff.x.front());
            right = std::max(right, staff.x.back());
        }
    return std::max({0., left - x, x - right});
}
std::vector<NonMusicLine> pageLines(const cv::Mat &gray, const std::vector<StaffTrace> &staves,
                                    const std::vector<StaffTrace> &facing) {
    auto music = staves;
    music.insert(music.end(), facing.begin(), facing.end());
    auto lines = detail::nonMusicLines(gray, music, false);
    for (auto &line : lines) {
        auto &points = line.points;
        points.erase(std::remove_if(points.begin(), points.end(),
                                    [&](const auto &point) {
                                        return besideStaves(facing, point.x) <
                                               besideStaves(staves, point.x);
                                    }),
                     points.end());
        if (line.level && !line.vertical)
            line.level = !askew(points, staves);
    }
    lines.erase(std::remove_if(lines.begin(), lines.end(),
                               [](const auto &line) {
                                   return line.kind == NonMusicLine::Kind::rule ||
                                          line.points.size() < 4;
                               }),
                lines.end());
    return lines;
}
std::vector<std::vector<cv::Point2d>> levelRows(const std::vector<NonMusicLine> &lines) {
    std::vector<std::vector<cv::Point2d>> rows;
    for (const auto &line : lines)
        if (line.kind == NonMusicLine::Kind::text && line.level)
            rows.push_back(line.points);
    return rows;
}
double lineAgreement(const PageModel &model, const PageModel &candidate,
                     const std::vector<NonMusicLine> &lines, cv::Size image_size) {
    double gain = 0., squares = 0.;
    for (const auto &line : lines) {
        const auto departure = [&](const PageModel &surface) {
            const auto flatness = nonMusicFlatness(surface, {line}, image_size);
            return flatness.departure() * flatness.support;
        };
        const double flatter = departure(model) - departure(candidate);
        gain += flatter;
        squares += flatter * flatter;
    }
    return squares > 0. ? gain / std::sqrt(squares) : 0.;
}
bool flatterPage(const PageModel &model, const PageModel &candidate,
                 const std::vector<StaffTrace> &staves, const std::vector<NonMusicLine> &lines,
                 cv::Size image_size, json &diagnostics) {
    const double agreement = lineAgreement(model, candidate, lines, image_size),
                 music = staffDeparture(model, staves),
                 candidate_music = staffDeparture(candidate, staves);
    diagnostics = {{"off_staff_gain", agreement},
                   {"staff_departure", music},
                   {"candidate_staff_departure", candidate_music}};
    return (agreement >= kAgreeingLines && candidate_music <= (1. + kStaffTolerance) * music) ||
           (agreement > -kAgreeingLines && candidate_music < (1. - kStaffTolerance) * music);
}
double pageDeparture(const PageModel &model, const std::vector<StaffTrace> &staves,
                     const MixedContent &content) {
    MeanDeparture text;
    for (const auto &row : content.text_rows)
        text.add(model, row);
    const double text_share = content.textShare();
    return (1. - text_share) * staffDeparture(model, staves) + text_share * text.value();
}

bool ruledTextPage(const std::vector<StaffTrace> &staves, const MixedContent &content,
                   const DocumentEvidence &evidence) {
    if (evidence.reference_boundary != "printed border")
        return false;
    const auto &edges = evidence.page_edges;
    for (const auto *side : {"left", "right", "top", "bottom"})
        if (!edges.count(side) || edges.at(side).size() < 8)
            return false;
    const auto level = [](const auto &row) {
        std::vector<double> ys;
        for (const auto &point : row)
            ys.push_back(point.y);
        return upperMedianOrZero(ys);
    };
    const double top = level(edges.at("top")), bottom = level(edges.at("bottom"));
    const double height = bottom - top;
    if (height <= 0.)
        return false;
    std::vector<double> levels;
    for (const auto &staff : staves) {
        const auto line = staffLine(staff, 2);
        if (line.empty())
            return false;
        levels.push_back(level(line));
    }
    std::sort(levels.begin(), levels.end());
    if (std::abs(levels.front() - top) > .04 * height ||
        std::abs(levels.back() - bottom) > .04 * height)
        return false;
    for (std::size_t i = 1; i < levels.size(); ++i) {
        if (levels[i] - levels[i - 1] < .42 * height)
            continue;
        std::vector<double> rows;
        for (const auto &row : content.text_rows) {
            const double y = level(row);
            if (y > levels[i - 1] + .04 * height && y < levels[i] - .04 * height)
                rows.push_back(y);
        }
        if (rows.size() >= 4) {
            const auto [first, last] = std::minmax_element(rows.begin(), rows.end());
            if (*last - *first > .20 * height)
                return true;
        }
    }
    return false;
}

PageResult fitPageWithStaves(const cv::Mat &gray, std::vector<StaffTrace> staves,
                             const AnalysisOptions &options, TextScript script,
                             const PipelineCallbacks &callbacks,
                             std::optional<cv::Rect> region = std::nullopt,
                             std::optional<double> lens = std::nullopt) {
    if (options.music == true || staves.empty())
        return fitMusicPage(gray, std::move(staves), options, callbacks, {}, lens);
    DocumentAlternative document(gray, region, options.crinkled, script,
                                 [&] { checkCancelled(callbacks); });
    if (auto inset = fitDocumentAroundMusicInset(gray, staves, document, region))
        return std::move(*inset);
    const auto content = measureMixedContent(gray, staves, region);
    if (staves.size() >= 2 && staves.size() <= 4 && content.text_rows.size() >= 4) {
        if (const auto *fit = document.get(); fit && ruledTextPage(staves, content, fit->second)) {
            auto result = document.result();
            result.model.diagnostics["ruled_text_frame"] = true;
            return result;
        }
    }
    if (content.textShare() < kMixedPageTextShare)
        return fitMusicPage(gray, std::move(staves), options, callbacks, {}, lens);
    PageResult music;
    {
        std::mutex callback_mutex;
        const auto shared = serializedCallbacks(callbacks, callback_mutex);
        parallelTasks(2, [&](int task) {
            if (task == 0)
                music = fitMusicPage(gray, staves, options, shared, {}, lens);
            else
                document.get();
        });
    }
    const double music_departure = pageDeparture(music.model, staves, content);
    json comparison = {{"text_share", content.textShare()}, {"music_departure", music_departure}};
    if (const auto *fit = document.get()) {
        const double departure = pageDeparture(fit->first, staves, content);
        comparison["document_departure"] = departure;
        if (departure <= music_departure * kDocumentFitRatio &&
            music_departure - departure >= kDocumentFitImprovement) {
            auto result = document.result();
            comparison["chosen"] = "document";
            result.model.diagnostics["mixed_page"] = comparison;
            return result;
        }
    }
    comparison["chosen"] = "music";
    std::vector<cv::Point2d> text_ends;
    for (const auto &row : content.text_rows)
        if (!row.empty()) {
            const auto [first, last] = horizontalEnds(row);
            text_ends.push_back(*first);
            text_ends.push_back(*last);
        }
    comparison["text_row_ends"] = points(text_ends);
    music.model.diagnostics["mixed_page"] = comparison;
    return music;
}

void setRegionReference(PageModel &model, const cv::Rect &region) {
    const auto upper_left =
        model.inverse({region.x + region.width * .2, region.y + region.height * .2});
    const auto lower_right =
        model.inverse({region.x + region.width * .8, region.y + region.height * .8});
    model.music_bounds = {upper_left.x, upper_left.y, lower_right.x, lower_right.y};
    model.diagnostics["music_bounds"] = model.music_bounds;
}

bool dividesAt(const PageFold &fold, double column, cv::Size size) {
    return std::abs(foldColumn(fold, (size.height - 1) / 2.) - column) <= .02 * size.width;
}

std::vector<PageFold> pageEnds(const Document &document,
                               std::optional<double> division = std::nullopt) {
    std::vector<PageFold> ends;
    const auto found = foundPageFolds(document);
    for (const auto &fold : *found)
        if (fold.vertical && (stronglyObservedFold(fold) ||
                              (division && dividesAt(fold, *division, document.gray.size()))))
            ends.push_back(fold);
    return ends;
}

constexpr const char *kPageMeeting = "page_meeting";

void recordMeeting(json &diagnostics, const PageFold &line) {
    diagnostics[kPageMeeting] = {{line.points.front().x, line.points.front().y},
                                 {line.points.back().x, line.points.back().y}};
}

std::optional<PageFold> recordedMeeting(const Document &document) {
    for (const auto &page : document.pages) {
        const auto recorded = page.model.diagnostics.find(kPageMeeting);
        if (recorded == page.model.diagnostics.end() || !recorded->is_array() ||
            recorded->size() != 2)
            continue;
        PageFold line;
        for (const auto &point : *recorded) {
            if (!point.is_array() || point.size() != 2 || !point[0].is_number() ||
                !point[1].is_number())
                return std::nullopt;
            line.points.emplace_back(point[0].get<double>(), point[1].get<double>());
        }
        if (finite(line.points[0]) && finite(line.points[1]) && line.points[1].y > line.points[0].y)
            return line;
    }
    return std::nullopt;
}

std::vector<PageFold> seenFrom(std::vector<PageFold> folds, cv::Point corner) {
    for (auto &fold : folds)
        for (auto &point : fold.points)
            point -= cv::Point2d(corner);
    return folds;
}

PageResult analyzePageRegion(const cv::Mat &gray, const cv::Rect &region,
                             const AnalysisOptions &options, TextScript script,
                             const PipelineCallbacks &callbacks, const std::vector<PageFold> &folds,
                             int blank_beside = 0) {
    const auto page_assessment = assessContent(gray(region));
    PageResult result;
    bool fitted = false;
    std::optional<std::string> music_failure;
    if (page_assessment["action"] == "passthrough" && options.music != true) {
        result = unwarpedFit(gray.size());
        result.model.diagnostics["reason"] = page_assessment["reason"];
        fitted = true;
    }
    if (!fitted && options.music != false) {
        try {
            const auto around =
                cv::Rect(region.x - blank_beside, region.y - blank_beside,
                         region.width + 2 * blank_beside, region.height + 2 * blank_beside) &
                cv::Rect({}, gray.size());
            auto staves = detectStaves(gray(around), seenFrom(folds, around.tl()));
            for (auto &staff : staves) {
                for (double &x : staff.x)
                    x += around.x;
                for (auto &row : staff.y)
                    for (double &y : row)
                        y += around.y;
                for (auto *endpoint : {&staff.left, &staff.right})
                    if (*endpoint)
                        **endpoint += cv::Point2d(around.x, around.y);
                for (auto *lost : {&staff.lost_left, &staff.lost_right})
                    if (*lost)
                        (*lost)->end += cv::Point2d(around.x, around.y);
                for (double &x : staff.reach.x)
                    x += around.x;
                for (auto &row : staff.reach.y)
                    for (double &y : row)
                        y += around.y;
            }
            result = fitPageWithStaves(gray, std::move(staves), options, script, callbacks, region);
            fitted = true;
        } catch (const NoMusicDetected &) {
            if (options.music == true)
                throw;
        } catch (const Error &error) {
            if (region.size() == gray.size())
                throw;
            music_failure = error.message().english();
        }
    }
    if (!fitted) {
        progress(callbacks, Message("Estimating document geometry for one side of the spread…"));
        try {
            auto [model, evidence] = fitDocumentRegion(
                gray, region, options.crinkled, [&] { checkCancelled(callbacks); }, script);
            result = {{}, std::move(model), std::move(evidence), {}, std::nullopt, std::nullopt};
        } catch (const InsufficientDocumentGeometry &) {
            result = unwarpedFit(gray.size());
            result.model.diagnostics["reason"] = "insufficient_foreground_geometry";
        } catch (const Error &error) {
            if (region.size() == gray.size())
                throw;
            result = unwarpedFit(gray.size());
            result.model.diagnostics["reason"] = "insufficient_foreground_geometry";
            result.model.diagnostics["document_fit_failure"] = error.message().english();
        }
    }
    if (music_failure)
        result.model.diagnostics["music_fit_failure"] = *music_failure;
    if (result.model.diagnostics.value("mode", "") == "passthrough")
        setRegionReference(result.model, region);
    result.model.diagnostics["content_assessment"] = page_assessment;
    if (!result.model.diagnostics.contains("source_region"))
        result.model.diagnostics["source_region"] = {region.x, region.y, region.x + region.width,
                                                     region.y + region.height};
    return result;
}

PageResult analyzedWithoutMusic(const cv::Mat &gray, const cv::Rect &region,
                                AnalysisOptions options, TextScript script,
                                const NoMusicDetected &missing,
                                const PipelineCallbacks &callbacks) {
    options.music = false;
    auto page = analyzePageRegion(gray, region, options, script, callbacks, {});
    page.model.diagnostics["music_not_found"] = missing.message().english();
    return page;
}

std::vector<cv::Rect> regionsDividedAt(cv::Size size, double column) {
    const int middle = std::clamp(static_cast<int>(std::lround(column)), 1, size.width - 1);
    return {{0, 0, middle, size.height}, {middle, 0, size.width - middle, size.height}};
}

std::vector<cv::Rect> lowResolutionPages(const cv::Mat &gray) {
    const int w = gray.cols, h = gray.rows;
    if (std::max(w, h) > 384 || std::min(w, h) < 80)
        return {};
    const cv::Rect whole(0, 0, w, h);
    if (w < h) {
        const cv::Rect print = cv::boundingRect(gray < 215);
        if (print.x > 0 && print.y > 0 && print.br().x < w && print.br().y < h &&
            print.width > .65 * w && print.height > .65 * h &&
            cv::countNonZero(gray < 215) > .04 * whole.area())
            return {whole};
        return {};
    }
    if (w < 1.1 * h || w > 1.85 * h)
        return {};
    const int top = h / 8, bottom = h - top;
    cv::Mat delta;
    cv::absdiff(gray.rowRange(top, bottom - 1), gray.rowRange(top + 1, bottom), delta);
    cv::min(delta, 60, delta);
    const auto activity = [&](int a, int b) { return cv::mean(delta.colRange(a, b))[0]; };
    const int span = w / 12;
    int fold = 0;
    double best = 1.e6;
    for (int x = 2 * w / 5; x < 3 * w / 5; ++x) {
        const double cost = activity(x - 1, x + 2) + 28. * std::abs(double(x) / w - .5);
        if (cost < best) {
            fold = x;
            best = cost;
        }
    }
    const double left = activity(span, fold - span), right = activity(fold + span, w - span);
    const auto valleys = gray.rowRange(top, bottom);
    double strength = 20.;
    int seam = 0;
    for (int x = 2 * w / 5; x < 3 * w / 5; ++x) {
        const double at = cv::mean(valleys.col(x))[0];
        const double before = cv::mean(valleys.colRange(x - span, x - span / 2))[0];
        const double after = cv::mean(valleys.colRange(x + span / 2, x + span))[0];
        const double depth = .5 * (before + after) - at;
        if (depth > strength && activity(x, x + 1) < 20.) {
            seam = x;
            strength = depth;
        }
    }
    const double quieter = std::min(left, right);
    if (quieter < 10. || activity(fold - 1, fold + 2) > .7 * quieter) {
        if (!seam || std::max(left, right) < 10. || (quieter < 10. && strength < 24.))
            return {};
        fold = seam;
    } else if (seam && std::abs(fold - seam) < span / 2)
        fold = seam;
    return regionsDividedAt(gray.size(), fold);
}

double smallPrintAngle(const cv::Mat &gray) {
    const int w = gray.cols, h = gray.rows;
    cv::Mat ink, smoothed;
    gray.convertTo(ink, CV_32F);
    cv::GaussianBlur(ink, smoothed, {1, 7}, 1.3);
    cv::subtract(smoothed, ink, ink);
    cv::min(ink, 40, ink);
    cv::max(ink, -40, ink);
    const auto alignment = [&](double slope) {
        double energy = 0.;
        for (int y = h / 10; y < h - h / 10; ++y) {
            double sum = 0.;
            for (int x = w / 7; x < w - w / 7; ++x) {
                const double at = y + slope * (x - .5 * (w - 1));
                int i = cvFloor(at);
                sum += (1. - at + i) * ink.at<float>(i, x) + (at - i) * ink.at<float>(i + 1, x);
            }
            energy += sum * sum;
        }
        return energy;
    };
    const double level = alignment(0.);
    double best = std::max(level * 1.12, 10. * w * w * h), slope = 0.;
    for (int i = -20; i <= 20; ++i) {
        const double score = alignment(.005 * i);
        if (score > best) {
            best = score;
            slope = .005 * i;
        }
    }
    return std::atan(slope);
}

std::optional<double> foldBetweenTextBlocks(const cv::Mat &bgr) {
    if (bgr.type() != CV_8UC3 || bgr.cols < 640 || bgr.cols < 1.12 * bgr.rows ||
        bgr.cols > 2.05 * bgr.rows)
        return {};
    cv::Mat view, gray;
    cv::resize(bgr, view, {640, cvRound(640. * bgr.rows / bgr.cols)}, 0., 0., cv::INTER_AREA);
    int colored = 0;
    for (int y = 0; y < view.rows; ++y) {
        const auto *pixels = view.ptr<cv::Vec3b>(y);
        for (int x = 0; x < view.cols; ++x)
            colored += pixels[x][2] - pixels[x][0] > 55;
    }
    if (colored < .10 * view.total())
        return {};
    cv::cvtColor(view, gray, cv::COLOR_BGR2GRAY);
    const int top = gray.rows / 6, bottom = gray.rows - top;
    int fold = 0, best = 0;
    for (int x = 246; x < 394; ++x) {
        int count = 0;
        for (int y = top; y < bottom; ++y) {
            const auto *row = gray.ptr<uchar>(y);
            count += std::min(row[x - 9], row[x + 9]) > std::max(row[x] + 4, 110);
        }
        if (count > best) {
            fold = x;
            best = count;
        }
    }
    if (best < .62 * (bottom - top))
        return {};
    cv::Mat paper;
    cv::morphologyEx(gray, paper, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, {5, 5}));
    const cv::Mat marks = paper - gray > 28;
    for (int sign : {-1, 1}) {
        const auto block = marks(cv::Rect(sign > 0 ? fold + 21 : fold - 140, gray.rows / 5, 119,
                                          gray.rows - 2 * (gray.rows / 5)));
        int rows = 0, cols = 0;
        for (int y = 0; y < block.rows; ++y)
            rows += cv::countNonZero(block.row(y)) >= 4;
        for (int x = 0; x < block.cols; ++x)
            cols += cv::countNonZero(block.col(x)) >= 2;
        if (rows < .10 * block.rows || cols < .33 * block.cols)
            return {};
        int crossings = 0, deep = 0;
        for (int y = top; y < bottom; ++y) {
            const auto *row = gray.ptr<uchar>(y);
            deep += row[fold + sign * 10] > *std::min_element(row + fold - 2, row + fold + 3) + 9;
            crossings += cv::countNonZero(marks.row(y).colRange(
                             sign > 0 ? fold + 5 : fold - 12, sign > 0 ? fold + 12 : fold - 5)) > 0;
        }
        if (crossings > .12 * (bottom - top) || deep < .51 * (bottom - top))
            return {};
    }
    return (fold + .5) * bgr.cols / view.cols - .5;
}

std::optional<std::vector<PageResult>> fitSpreadRegions(const Document &document,
                                                        std::vector<cv::Rect> regions,
                                                        const AnalysisOptions &options,
                                                        const PipelineCallbacks &callbacks) {
    if (regions.size() != 2)
        return std::nullopt;
    const auto &gray = document.gray;
    const double middle_row = (gray.rows - 1) / 2.;
    auto folds = pageEnds(document, regions[1].x);
    std::optional<PageFold> meeting;
    if (const auto dividing = std::find_if(
            folds.begin(), folds.end(),
            [&](const PageFold &fold) { return dividesAt(fold, regions[1].x, gray.size()); });
        dividing != folds.end()) {
        regions = regionsDividedAt(gray.size(), foldColumn(*dividing, middle_row));
    } else {
        meeting = meetingBetweenPrint(gray, regions[1].x);
        regions = regionsDividedAt(gray.size(), foldColumn(*meeting, middle_row));
        folds.push_back(*meeting);
    }
    std::vector<PageResult> pages(regions.size());
    std::array<std::exception_ptr, 2> without_staves;
    std::mutex callback_mutex;
    const auto shared = serializedCallbacks(callbacks, callback_mutex);
    parallelTasks(static_cast<int>(regions.size()), [&](int side) {
        try {
            pages[side] = analyzePageRegion(gray, regions[side], options, document.image.script,
                                            shared, folds);
        } catch (const NoMusicDetected &missing) {
            without_staves[side] = std::current_exception();
            pages[side] = analyzedWithoutMusic(gray, regions[side], options, document.image.script,
                                               missing, shared);
        }
        pages[side].model.diagnostics["page_side"] = side == 0 ? "left" : "right";
    });
    if (without_staves[0] && without_staves[1])
        std::rethrow_exception(without_staves[0]);
    if (meeting)
        for (auto &page : pages)
            recordMeeting(page.model.diagnostics, *meeting);
    return pages;
}

void recordRegion(json &diagnostics, const cv::Rect &region, std::size_t side) {
    diagnostics["source_region"] = {region.x, region.y, region.br().x, region.br().y};
    diagnostics["page_side"] = side == 0 ? "left" : "right";
}

AnalysisOptions fittingOptions(AnalysisOptions options) {
    if (flattens(options))
        options.crinkled = false;
    return options;
}

std::vector<NonMusicLine> evidenceLines(const DocumentEvidence &evidence) {
    using Kind = NonMusicLine::Kind;
    std::vector<NonMusicLine> lines;
    for (const auto &row : evidence.text_baselines)
        lines.push_back({Kind::text, false, true, 1., row});
    for (const auto &line : evidence.reference_lines)
        lines.push_back({Kind::rule, line.orientation == 0, true, 1., line.points});
    const bool paper = evidence.reference_boundary == "paper edges";
    const auto vertical = [](const std::string &side) { return side == "left" || side == "right"; };
    for (const auto &[side, points] : evidence.page_edges)
        lines.push_back({paper ? Kind::paper_edge : Kind::frame, vertical(side), true,
                         paper ? .5 : 1., points});
    if (!paper)
        for (const auto &[side, points] : evidence.physical_page_edges)
            lines.push_back({Kind::paper_edge, vertical(side), true, .5, points});
    return lines;
}

FlatPageEvidence flatPageEvidence(const Document &document, const PageResult &page) {
    FlatPageEvidence evidence{page.staves, {}, {}};
    if (page.staves.empty()) {
        if (page.evidence)
            evidence.lines = evidenceLines(*page.evidence);
    } else {
        auto music = page.staves;
        for (const auto &other : document.pages)
            if (&other != &page)
                music.insert(music.end(), other.staves.begin(), other.staves.end());
        evidence.lines = nonMusicLines(document.gray, music);
        for (auto &rule : detectVerticalRules(document.gray, page.staves))
            if (rule.kind == "barline")
                evidence.lines.push_back(
                    {NonMusicLine::Kind::rule, true, true, 1., std::move(rule.points)});
        std::vector<double> spacings;
        for (const auto &staff : page.staves)
            spacings.push_back(staff.spacing());
        evidence.marks = detectRoundMarks(document.gray, upperMedianOrZero(spacings));
    }
    const auto region = page.model.diagnostics.find("source_region");
    if (region == page.model.diagnostics.end() || !region->is_array() || region->size() != 4)
        return evidence;
    const cv::Rect2d bounds((*region)[0].get<double>(), (*region)[1].get<double>(),
                            (*region)[2].get<double>() - (*region)[0].get<double>(),
                            (*region)[3].get<double>() - (*region)[1].get<double>());
    const auto outside = [&](const std::vector<cv::Point2d> &points) {
        const auto inside = std::count_if(points.begin(), points.end(), [&](cv::Point2d point) {
            return bounds.contains(point);
        });
        return static_cast<std::size_t>(inside) * 5 < points.size() * 4;
    };
    evidence.lines.erase(
        std::remove_if(evidence.lines.begin(), evidence.lines.end(),
                       [&](const NonMusicLine &line) { return outside(line.points); }),
        evidence.lines.end());
    evidence.marks.erase(std::remove_if(evidence.marks.begin(), evidence.marks.end(), outside),
                         evidence.marks.end());
    return evidence;
}

void straightenStaffEnds(PageResult &page, const cv::Mat &gray) {
    auto &model = page.model;
    const auto &bounds = model.music_bounds;
    const double width = bounds[2] - bounds[0];
    if (!model.height_bounds || page.automatic_model ||
        model.diagnostics.value("mode", "") != "music" || page.staves.size() < 6 ||
        page.staves.size() > 32 || !(width > 0.) ||
        model.diagnostics.value("line_residual_p95_px", 0.) < 1.75)
        return;
    ProfileField field{bounds, {}};
    field.steep = true;
    std::vector<Points> checks;
    constexpr int n = ProfileField::knots;
    constexpr int shoulder = 10, steps = 16;
    const double unit = width / (n - 1);
    int active = 0;
    for (const auto &staff : page.staves) {
        const auto level = staffLevels(model, staff);
        if (!level)
            continue;
        const double pitch = ((*level)[4] - (*level)[0]) * .25, y = (*level)[2];
        if (!(pitch > .003 * width && pitch < .03 * width))
            continue;
        if (!field.rows.empty() && y - field.rows.back().y < 5. * pitch)
            return;
        auto &row = field.rows.emplace_back(ProfileField::Row{y, Eigen::VectorXd::Zero(n)});
        auto &check = checks.emplace_back();
        const auto center = model.inverse(staffLine(staff, 2));
        if (center.size() < 8 || !std::all_of(center.begin(), center.end(), isFinite) ||
            !std::is_sorted(center.begin(), center.end(), [](auto a, auto b) { return a.x < b.x; }))
            continue;
        for (int side : {0, 1}) {
            const double edge = bounds[2 * side], direction = side ? -1. : 1.;
            const auto index = [&](int i) { return side ? n - 1 - i : i; };
            std::vector<cv::Point2d> train, test;
            double shift = 0., rate = 0.;
            int previous = steps * shoulder;
            for (int i = steps * shoulder; i >= 0; --i) {
                const double x = edge + direction * i * unit / steps;
                double predicted = shift + rate * (previous - i);
                if (previous - i >= 8) {
                    auto b = std::lower_bound(center.begin(), center.end(), x,
                                              [](auto p, double x) { return p.x < x; });
                    if (b == center.begin() || b == center.end())
                        continue;
                    const auto &a = b[-1];
                    if (!(b->x > a.x) || b->x - a.x > .1 * width)
                        continue;
                    predicted = a.y - y + (b->y - a.y) * (x - a.x) / (b->x - a.x);
                }
                Points probes;
                probes.reserve(10);
                for (double v : *level)
                    for (int sign : {-1, 1})
                        probes.push_back(model.forward({x, v + predicted + sign * .5 * pitch}));
                const auto offset = staffOffset(gray, probes, 0);
                if (!offset || std::abs(*offset) > .31)
                    continue;
                const double value = predicted + *offset * pitch;
                if (i % 3 == 1) {
                    test.emplace_back(x, y + value);
                    continue;
                }

                if (!train.empty())
                    rate = .72 * rate + .28 * std::clamp((value - shift) / (previous - i),
                                                         -.55 * unit / steps, .55 * unit / steps);
                shift = value;
                previous = i;
                train.emplace_back(double(i) / steps, value);
            }
            if (previous > 22 && previous <= 3 * steps && train.size() >= 32 && test.size() >= 12) {
                const double edgeT = train.back().x;
                double a = 0., b = 0., c = 0., d = 0., e = 0.;
                for (auto p : train) {
                    const double u = p.x - edgeT;
                    if (u > 1.1)
                        continue;
                    a += 1.;
                    b += u;
                    c += p.y;
                    d += u * u;
                    e += p.y * u;
                }
                if (a >= 6 && a * d - b * b > .4) {
                    const double slope = (a * e - b * c) / (a * d - b * b);
                    const double base = (c - slope * b) / a;
                    if (std::abs(base) > .28 * pitch && std::abs(slope) < .50 * unit &&
                        slope * base < 0. && std::abs(base - slope * edgeT) < 3.6 * pitch) {
                        for (int i = previous - 1; i >= 0; --i) {
                            const double t = double(i) / steps;
                            train.emplace_back(t, base + (t - edgeT) * slope);
                        }
                        previous = 0;
                    }
                }
            }

            if (train.size() < 32 || test.size() < 12 || previous > 22) {
                int tip = 0;
                for (auto p : center) {
                    const double t = direction * (p.x - edge) / unit;
                    if (t < 0. || t > shoulder)
                        continue;
                    train.emplace_back(t, p.y - y);
                    tip += t < 3. && std::abs(p.y - y) > .4 * pitch;
                }
                if (tip < 3)
                    continue;
                test.clear();
                for (int line : {0, 1, 3, 4})
                    for (auto p : model.inverse(staffLine(staff, line))) {
                        const double t = direction * (p.x - edge) / unit;
                        if (t >= 0. && t < 4. && finite(p))
                            test.emplace_back(p.x, p.y + y - (*level)[line]);
                    }
                if (test.size() < 5)
                    continue;
            }
            std::array<double, shoulder> fit{};
            bool valid = true;
            for (int k = 0; k < shoulder; ++k) {
                double w = 0., u = 0., v = 0., uu = 0., uv = 0.;
                for (const auto p : train) {
                    const double dx = p.x - k;
                    const double weight = std::exp(-1.65 * dx * dx);
                    w += weight;
                    u += dx * weight;
                    v += p.y * weight;
                    uu += dx * dx * weight;
                    uv += dx * p.y * weight;
                }
                if (w * uu - u * u > .002)
                    fit[k] = (uu * v - u * uv) / (w * uu - u * u);
                else if (k >= 2 && k < 9)
                    fit[k] = fit[k - 1] * .64;
                else if (k < 2)
                    valid = false;
                if (std::abs(fit[k]) > 4.5 * pitch ||
                    (k > 0 && std::abs(fit[k] - fit[k - 1]) > .58 * unit))
                    valid = false;
                fit[k] *= std::min(1., (shoulder - k) / 3.);
            }
            if (!valid || std::abs(fit[0]) < .30 * pitch || std::abs(fit[8]) > .25 * pitch)
                continue;
            for (int i = 0; i < shoulder; ++i)
                row.offset[index(i)] = fit[i];
            check.insert(check.end(), test.begin(), test.end());
            ++active;
        }
    }
    if (active < 2 || field.rows.size() < 6)
        return;
    for (std::size_t j = 1; j < field.rows.size(); ++j) {
        const auto &a = field.rows[j - 1], &b = field.rows[j];
        if ((b.offset - a.offset).cwiseAbs().maxCoeff() > .22 * (b.y - a.y))
            return;
    }
    for (double strength : {1., .8}) {
        field.strength = strength;
        auto trial = composeAlignment(model, field);
        double strain;
        if (!isSafeCorrection(model, trial, field, gray.size(), strain))
            continue;
        double before = 0., after = 0.;
        for (std::size_t j = 0; j < checks.size(); ++j) {
            const auto &points = checks[j];
            const auto updated = trial.inverse(model.forward(points));
            const double target = field.rows[j].y;
            double old = 0., residual = 0.;
            for (std::size_t i = 0; i < points.size(); ++i) {
                if (!finite(updated[i]))
                    return;
                old += std::abs(points[i].y - target);
                residual += std::abs(updated[i].y - target);
            }
            if (old > 0. && residual >= .85 * old)
                return;
            before += old;
            after += residual;
        }
        if (!(before > 0.) || after > .55 * before ||
            staffDeparture(trial, page.staves) > staffDeparture(model, page.staves) + .00015)
            continue;
        storeGridDiagnostics(trial);
        trial.diagnostics["staff_end_relief"] = {
            {"ends", active}, {"strain", strain}, {"held_ratio", after / before}};
        model = std::move(trial);
        break;
    }
}

void refineStaffRelief(PageResult &page) {
    auto &model = page.model;
    const auto size = model.offset_grid.size();
    if (!model.height_bounds || size.width < 24 || size.height < 24 || page.staves.size() < 6 ||
        page.automatic_model || model.diagnostics.value("line_residual_p95_px", 0.) < 3.)
        return;
    const auto bounds = *model.height_bounds;
    const double sx = (size.width - 1.) / (bounds[2] - bounds[0]),
                 sy = (size.height - 1.) / (bounds[3] - bounds[1]);
    if (!(sx > 16. && sy > 16. && sx < 512. && sy < 512.))
        return;
    cv::Mat field = cv::Mat::zeros(size, CV_64FC2);
    const auto measure = [&](const PageModel &candidate, bool train) {
        std::vector<double> errors;
        for (const auto &staff : page.staves) {
            if (staff.x.size() < 20)
                continue;
            std::vector<cv::Point2d> samples;
            for (std::size_t k = 0; k < staff.x.size(); ++k)
                if ((k % 3 != 0) == train && std::isfinite(staff.y[k][2]))
                    samples.emplace_back(staff.x[k], staff.y[k][2]);
            if (samples.size() < 6)
                continue;
            const auto [flat, surface] = candidate.inverseWithSurface(samples);
            std::vector<double> ordinates;
            for (const auto &p : flat)
                if (finite(p))
                    ordinates.push_back(p.y);
            if (ordinates.size() != flat.size())
                return 1.;
            auto mid = ordinates.begin() + ordinates.size() / 2;
            std::nth_element(ordinates.begin(), mid, ordinates.end());
            for (std::size_t i = 0; i < flat.size(); ++i) {
                const double delta = flat[i].y - *mid;
                if (!train) {
                    errors.push_back(std::abs(delta));
                    continue;
                }
                const int x = cvRound((surface[i].x - bounds[0]) * sx);
                const int y = cvRound((surface[i].y - bounds[1]) * sy);
                if (x >= 0 && x < size.width && y >= 0 && y < size.height && std::abs(delta) < .009)
                    field.at<cv::Vec2d>(y, x) += cv::Vec2d(std::clamp(delta, -.004, .004), 1.);
            }
        }
        if (errors.size() < 100)
            return 0.;
        auto at = errors.begin() + errors.size() * 95 / 100;
        std::nth_element(errors.begin(), at, errors.end());
        return *at;
    };
    const double before = measure(model, false);
    if (before < .001 || before > .008 || measure(model, true) > 0.)
        return;
    cv::GaussianBlur(field, field, {}, .022 * sx, .028 * sy, cv::BORDER_CONSTANT);
    double amplitude = 0.;
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x) {
            auto &cell = field.at<cv::Vec2d>(y, x);
            const double shift = cell[0] / (cell[1] + .01);
            cell = {0., shift};
            if (x > 0)
                amplitude =
                    std::max(amplitude, sx * std::abs(shift - field.at<cv::Vec2d>(y, x - 1)[1]));
            if (y > 0)
                amplitude =
                    std::max(amplitude, sy * std::abs(shift - field.at<cv::Vec2d>(y - 1, x)[1]));
        }
    PageModel trial = model;
    trial.offset_grid = model.offset_grid.clone();
    trial.offset_grid += field * (.045 / std::max(.045, amplitude));
    trial.rebuild();
    const double after = measure(trial, false);
    if (after >= .86 * before)
        return;
    auto &report = trial.diagnostics;
    report["staff_relief"] = {{"before_p95", before}, {"after_p95", after}};
    auto &grid = report["offset_grid"];
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x) {
            const auto v = trial.offset_grid.at<cv::Vec2d>(y, x);
            grid[y][x] = {v[0], v[1]};
        }
    model = std::move(trial);
}

bool flatToTheEdge(const PageResult &page, const cv::Mat &gray) {
    if (page.staves.size() < 4 || page.folds || page.seen_by_facing || page.automatic_model ||
        page.model.diagnostics.value("mode", "") != "music")
        return false;
    const int w = gray.cols, h = gray.rows;
    if (w >= h || w < 300 || cv::countNonZero(gray > 248) < .57 * gray.total())
        return false;
    const auto printed = [&](cv::Rect area) {
        const auto band = gray(area);
        const int ink = cv::countNonZero(band < 170);
        return ink > .002 * band.total() && ink < .3 * band.total();
    };
    const int x = w / 38, y = h / 38;
    if (!printed({0, 0, w, y}) && !printed({0, h - y, w, y}) && !printed({0, 0, x, h}) &&
        !printed({w - x, 0, x, h}))
        return false;
    std::vector<double> variation;
    for (const auto &staff : page.staves) {
        if (staff.x.size() < 6 || staff.x.back() - staff.x.front() < .6 * w)
            continue;
        std::vector<double> samples;
        for (const auto &row : staff.y)
            if (std::isfinite(row[2]))
                samples.push_back(row[2]);
        if (samples.size() < 6)
            continue;
        std::sort(samples.begin(), samples.end());
        const auto trim = samples.size() / 12;
        variation.push_back(samples[samples.size() - 1 - trim] - samples[trim]);
    }
    if (variation.size() < 4)
        return false;
    std::sort(variation.begin(), variation.end());
    const double typical = variation[variation.size() * 3 / 4] / w;
    const double worst = variation.back() / w;
    if (typical <= .0045 && worst <= .008)
        return true;
    const int depth = std::max(3, cvRound(.008 * h));
    return typical <= .012 && worst <= .021 && printed({0, 0, w, 2 * depth}) &&
           printed({0, h - 2 * depth, w, 2 * depth}) &&
           (printed({0, 0, w, depth}) || printed({0, h - depth, w, depth}));
}

void evenCameraMargins(PageResult &page, const cv::Mat &gray) {
    auto &m = page.model;
    if (page.staves.size() < 5 || page.automatic_model || page.folds || page.seen_by_facing ||
        m.diagnostics.value("mode", "") != "music" || std::min(gray.cols, gray.rows) < 750 ||
        std::abs(m.axis_tilt) > .16)
        return;
    double x0 = 2, y0 = 2, x1 = -2, y1 = -2;
    std::vector<cv::Point2d> samples;
    for (const auto &s : page.staves) {
        for (std::size_t k = 0; k < s.x.size(); ++k) {
            for (int line : {0, 4}) {
                cv::Point2d p{s.x[k], s.y[k][line]};
                if (!finite(p))
                    continue;
                auto f = m.inverse(p);
                if (!finite(f))
                    return;
                x0 = std::min(f.x, x0);
                x1 = std::max(f.x, x1);
                y0 = std::min(f.y, y0);
                y1 = std::max(f.y, y1);
                if (k % 8 == 0 || k + 1 == s.x.size())
                    samples.push_back(p);
            }
        }
    }
    if (x1 - x0 < .7 || x1 - x0 > 1.45 || y1 - y0 < .45 || y1 - y0 > 2.)
        return;
    struct Margin {
        double start, span, anchor, distance;
        int sign;
        bool vertical;
        std::array<double, 81> shifts{};
        double inward(double along, double across) const {
            const double d = (across - anchor) * sign;
            if (d <= 0.)
                return 0.;
            double k = 80 * std::clamp((along - start) / span, 0., 1.);
            int i = std::min(79, int(k));
            double change = shifts[i] + (shifts[i + 1] - shifts[i]) * (k - i);
            double t = std::clamp(d / distance, 0., 1.);
            return sign * change * (t * t * (3. - 2. * t)) *
                   std::clamp(1. - (d - distance) / .12, 0., 1.);
        }
    };
    std::vector<Margin> margins;
    for (int side = 0; side < 4; ++side) {
        const bool v = side % 2;
        const int sign = side < 2 ? -1 : 1;
        const double anchor = v ? (sign < 0 ? y0 : y1) : (sign < 0 ? x0 : x1);
        const double start = (v ? x0 : y0) - .09, span = (v ? x1 : y1) - start + .09;
        std::array<double, 81> room;
        for (int i = 0; i <= 80; ++i) {
            const double along = start + span * i / 80.;
            const auto border = [&](double d) {
                const double across = anchor + sign * d;
                auto p = m.forward(v ? cv::Point2d(along, across) : cv::Point2d(across, along));
                return v ? (sign < 0 ? p.y : gray.rows - 1. - p.y)
                         : (sign < 0 ? p.x : gray.cols - 1. - p.x);
            };
            double lo = 0, hi = .20;
            if (border(hi) < 0.) {
                for (int n = 0; n < 10; ++n) {
                    double mid = (lo + hi) * .5;
                    if (border(mid) < 0.)
                        hi = mid;
                    else
                        lo = mid;
                }
            }
            room[i] = hi;
        }
        const int trim = v || room[0] < .04 || room[80] < .04 ? 4 : 0;
        const auto minmax = std::minmax_element(room.begin() + trim, room.end() - trim);
        double low = *minmax.first, high = *minmax.second;
        if (low > .145 || low < .003 || high - low < .0025)
            continue;
        const int alongN = cvRound(920 * (span - .12));
        cv::Mat scan(58, alongN, CV_8U, cv::Scalar(0));
        for (int r = 0; r < scan.rows; ++r) {
            double a = anchor + sign * (low + (r - 14.) / 920.);
            for (int i = 0; i < alongN; ++i) {
                double b = start + .060 + i / 920.;
                auto p = m.forward(v ? cv::Point2d(b, a) : cv::Point2d(a, b));
                if (p.x >= 0. && p.y >= 0. && p.x <= gray.cols - 1 && p.y <= gray.rows - 1)
                    scan.at<uchar>(r, i) = gray.at<uchar>(cvRound(p.y), cvRound(p.x));
            }
        }
        cv::Mat paper, labels, stats, centers;
        cv::morphologyEx(scan, paper, cv::MORPH_CLOSE,
                         cv::getStructuringElement(cv::MORPH_RECT, {13, 13}));
        int count = cv::connectedComponentsWithStats((paper - scan > 28) & (paper > 105), labels,
                                                     stats, centers);
        bool ink = false;
        for (int i = 1; i < count; ++i) {
            const auto *r = stats.ptr<int>(i);
            int x = r[0], y = r[1], w = r[2], h = r[3];
            if (r[4] < 10 || w < 2 || h < 3 || x < 3 || x + w > alongN - 4 || y + h < 10 ||
                y > 39 || y + h >= scan.rows - 2 || w > 54 || h > 42)
                continue;
            if (scan.at<uchar>(y + h + 2, x + w / 2) < 100 ||
                scan.at<uchar>(y + h / 2, x - 3) < 90 || scan.at<uchar>(y + h / 2, x + w + 3) < 90)
                continue;
            ink = true;
            break;
        }
        const bool closeSide =
            !v && low < .032 && high - low > .012 && cv::mean(scan.rowRange(0, 8))[0] > 110;
        if (!ink && !closeSide &&
            (v || high - low > .016 || high - low < .005 ||
             cv::mean(scan.rowRange(0, 8))[0] < 185 ||
             cv::countNonZero(scan.rowRange(0, 14) < 110) < 4))
            continue;
        double distance = std::min({high, low + .026, low * 1.62 + .006});
        if (v) {
            auto observed = room;
            for (int i = 0; i <= 80; ++i) {
                const double along = start + span * i / 80.;
                int light = 0, dark = 0;
                for (int j = 0; j <= 96 && j * .002 < room[i]; ++j) {
                    auto p = m.forward({along, anchor + sign * j * .002});
                    if (!(p.x >= 0 && p.x <= gray.cols - 1 && p.y >= 0 && p.y <= gray.rows - 1))
                        break;
                    const int value = gray.at<uchar>(cvRound(p.y), cvRound(p.x));
                    if (value >= 110)
                        ++light;
                    dark = value < 74 ? dark + 1 : 0;
                    if (dark == 5 && light >= 6) {
                        observed[i] = std::max(.014, (j - 8) * .002);
                        break;
                    }
                }
            }
            const auto sensor = room;
            for (int i = 1; i < 80; ++i) {
                if (observed[i] >= sensor[i] ||
                    (observed[i - 1] >= sensor[i - 1] && observed[i + 1] >= sensor[i + 1]))
                    continue;
                // A pencil stroke can mimic an isolated dip in the paper edge.
                const double adjacent = std::min(observed[i - 1], observed[i + 1]);
                const bool isolated = observed[i] + .024 < adjacent;
                const double boundary = isolated ? adjacent : observed[i];
                const int extend = i <= 10 || i >= 70 || isolated ? 3 : 1;
                for (int k = std::max(0, i - extend); k <= std::min(80, i + extend); ++k)
                    room[k] = std::min(room[k], boundary + .002 * std::abs(i - k));
            }
        }
        Margin margin{start, span, anchor, distance, sign, v};
        double amplitude = 0;
        for (int i = 0; i <= 80; ++i) {
            const double shift = distance - room[i];
            margin.shifts[i] = std::clamp(shift, -.48 * distance, .56 * distance);
            amplitude = std::max(amplitude, std::abs(margin.shifts[i]));
        }
        if (amplitude < .0018)
            continue;
        for (int j = 0; j < 2; ++j) {
            auto a = margin.shifts;
            for (int i = 1; i < 80; ++i)
                margin.shifts[i] = .25 * (a[i - 1] + 2 * a[i] + a[i + 1]);
        }
        margins.push_back(margin);
    }
    if (margins.empty())
        return;
    PageModel trial = m;
    const double c = std::cos(m.axis_tilt), s = std::sin(m.axis_tilt);
    const auto surface = [&](double x, double y) {
        return cv::Point2d(m.unarc(c * x + s * y), -s * x + c * y);
    };
    std::array<double, 4> bounds{2., 2., -2., -2.};
    for (double x : {x0 - .18, x1 + .18})
        for (double y : {y0 - .18, y1 + .18}) {
            auto uv = surface(x, y);
            bounds[0] = std::min(bounds[0], uv.x);
            bounds[2] = std::max(bounds[2], uv.x);
            bounds[1] = std::min(bounds[1], uv.y);
            bounds[3] = std::max(bounds[3], uv.y);
        }
    trial.height_bounds = bounds;
    const int nx = std::max(100, m.offset_grid.cols), ny = std::max(136, m.offset_grid.rows);
    trial.offset_grid = cv::Mat(ny, nx, CV_64FC2);
    trial.height_grid = cv::Mat(ny, nx, CV_64F);
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            double u = bounds[0] + (bounds[2] - bounds[0]) * i / (nx - 1.);
            double v = bounds[1] + (bounds[3] - bounds[1]) * j / (ny - 1.);
            double x = m.arc(u) * c - v * s, y = m.arc(u) * s + v * c;
            double ax = x, ay = y;
            for (const auto &margin : margins) {
                if (margin.vertical)
                    ay -= margin.inward(x, y);
                else
                    ax -= margin.inward(y, x);
            }
            auto uv = surface(ax, ay);
            const auto a = m.embedding(uv.x, uv.y)[0];
            trial.offset_grid.at<cv::Vec2d>(j, i) = {a[0] - u, a[1] - v};
            trial.height_grid.at<double>(j, i) = a[2] - m.depth(u) - v * m.cross(u)[0];
        }
    trial.rebuild();
    // Agreement at the staves does not rule out a fold at a distant corner.
    if (detail::coverage(trial, gray.size()) != detail::Coverage::whole)
        return;
    double worst = 0;
    for (const auto &q : samples) {
        auto f = trial.inverse(q);
        if (!finite(f))
            return;
        worst = std::max(worst, cv::norm(f - m.inverse(q)));
    }
    if (worst > .0018)
        return;
    trial.diagnostics["camera_margins"] = {{"sides", margins.size()},
                                           {"maximum_staff_motion", worst}};
    storeGridDiagnostics(trial);
    m = std::move(trial);
}

void protectCornerPrint(PageResult &page, const cv::Mat &gray) {
    auto &model = page.model;
    if (page.staves.size() < 6 || model.camera_skew != 0. || page.automatic_model ||
        model.diagnostics.value("mode", "") != "music" || std::min(gray.rows, gray.cols) < 500)
        return;
    const int w = gray.cols, h = gray.rows;
    for (int sign : {1, -1}) {
        const int edge = sign == 1 ? 0 : w - 1;
        const auto top = model.inverse({double(edge), .12 * h});
        const auto bottom = model.inverse({double(edge), .91 * h});
        const auto far = model.inverse({double(w - 1 - edge), .12 * h});
        const double span = std::abs(far.x - top.x);
        if (!(span > 0. && sign * (bottom.x - top.x) > .04 * span))
            continue;
        const auto adjust = [&](double room, double y) {
            PageModel trial = model;
            trial.camera_skew = sign * std::min(.022, room * w / (.91 * h - y));
            trial.rebuild();
            const auto error = [&](const PageModel &m) {
                double worst = 0.;
                for (const auto &staff : page.staves) {
                    double low = 1.e10, high = -low;
                    for (std::size_t k = 0; k < staff.x.size(); ++k) {
                        const auto q = m.inverse({staff.x[k], staff.y[k][2]});
                        low = std::min(low, q.y);
                        high = std::max(high, q.y);
                    }
                    worst = std::max(worst, high - low);
                }
                return worst;
            };
            const double limit = error(model) + .00025 * span;
            if (error(trial) > limit) {
                const double initial = trial.axis_tilt;
                double best = error(trial), angle = 0.;
                for (int i : {-1, 1, -2, 2, -3, 3}) {
                    trial.axis_tilt = initial + i * .0005;
                    trial.rebuild();
                    const double cost = error(trial);
                    if (cost < best) {
                        angle = i * .0005;
                        best = cost;
                    }
                }
                if (best > limit) {
                    trial = model;
                    trial.camera_skew = sign * .006;
                    trial.rebuild();
                    if (error(trial) <= error(model) + .00065 * span) {
                        trial.diagnostics["camera_skew"] = trial.camera_skew;
                        model = std::move(trial);
                    }
                    return;
                }
                trial.axis_tilt = initial + angle;
                trial.diagnostics["axis_tilt"] = trial.axis_tilt;
                trial.rebuild();
            }
            if (error(trial) <= limit) {
                trial.diagnostics["camera_skew"] = trial.camera_skew;
                model = std::move(trial);
            }
        };
        const int d = w / 100;
        cv::Rect area(sign > 0 ? d : w - 10 * d, h / 16, 9 * d, h / 8);
        cv::Mat paper;
        cv::morphologyEx(gray(area), paper, cv::MORPH_CLOSE,
                         cv::getStructuringElement(cv::MORPH_RECT, {d, d}));
        cv::Mat labels, stats, centers;
        const int n = cv::connectedComponentsWithStats((paper - gray(area) > 42) & (paper > 85),
                                                       labels, stats, centers);
        for (int i = 1; i < n; ++i) {
            const auto *r = stats.ptr<int>(i);
            if (r[4] < .12 * d * d || r[2] < .6 * d || r[2] > 3 * d || r[3] < .8 * d ||
                r[3] > 3 * d || r[0] <= 0 || r[0] + r[2] >= area.width)
                continue;
            const cv::Point2d ink(area.x + r[0] + (sign < 0 ? r[2] : 0), area.y + r[1]);
            const auto p = model.inverse(ink);
            const double lost = (bottom.x - p.x) * sign / span;
            if (!(lost > 0. && lost < .025))
                continue;
            adjust(lost + .006, ink.y);
            return;
        }
        for (const auto &staff : page.staves) {
            const auto &end = sign > 0 ? staff.left : staff.right;
            if (!end || end->y > .38 * h)
                continue;
            const auto q = model.inverse(*end);
            const double gap = (q.x - bottom.x) * sign / span;
            if (gap > -.01 && gap < .012) {
                adjust(.021 - gap, end->y);
                return;
            }
        }
    }
}

void finishFit(const Document &document, PageResult &page, const AnalysisOptions &options) {
    const auto lens = focalPrior(document);
    auto &report = page.model.diagnostics;
    if ((report.contains("document_aspect") || report.contains("panel_aspect")) &&
        (flattens(options) ||
         (lens && *lens > 1.8 * std::max(document.gray.cols, document.gray.rows)))) {
        page.model.height_scale = 1.;
        report.erase("height_scale");
        report.erase("document_aspect");
        report.erase("panel_aspect");
    }
    if (flattens(options) && report.value("mode", "") != "passthrough")
        page.model = fitFlatPage(page.model, flatPageEvidence(document, page), document.gray.size(),
                                 lens, options.correction == Correction::Rotation);
    if (document.pages.size() == 1 && !options.boundary && options.correction == Correction::Full) {
        if (options.music != true && flatToTheEdge(page, document.gray)) {
            auto flat = unwarpedFit(document.gray.size());
            flat.model.diagnostics["input_quarter_turns"] = document.image.automatic_quarter_turns;
            flat.model.diagnostics["flat_margin_print"] = true;
            page = std::move(flat);
        } else {
            protectCornerPrint(page, document.gray);
            refineStaffRelief(page);
            straightenStaffEnds(page, document.gray);
            evenCameraMargins(page, document.gray);
        }
    }
    page.controls = initialControls(page);
}

PageResult fitBesideBoundary(const Document &document, std::size_t side,
                             const AnalysisOptions &options, const PipelineCallbacks &callbacks) {
    const auto size = document.gray.size();
    const auto boundary = *userBoundary(document, side);
    const auto region = regionBeside(boundary, size);
    constexpr int least_readable = 64;
    PageResult page;
    if (!corrects(options) || std::min(region.width, region.height) < least_readable) {
        page = corrects(options) ? unwarpedFit(size) : uncorrectedFit(size);
        setRegionReference(page.model, region);
    } else {
        const auto gray = withoutFacingPage(document.gray, boundary);
        std::vector<PageFold> ends{boundary.fold};
        if (boundary.fold.vertical)
            for (auto &end : pageEnds(document)) {
                const double across =
                    (foldColumn(end, (size.height - 1) / 2.) - region.x) / region.width;
                if (side == 0 ? across < .5 : across > .5)
                    ends.push_back(std::move(end));
            }
        try {
            page = analyzePageRegion(gray, region, options, document.image.script, callbacks, ends,
                                     gray.cols / 20);
        } catch (const NoMusicDetected &missing) {
            page = analyzedWithoutMusic(gray, region, options, document.image.script, missing,
                                        callbacks);
        }
    }
    recordRegion(page.model.diagnostics, region, side);
    return page;
}

template <class Visit>
void eachStaffPoint(const std::vector<StaffTrace> &staves, const Visit &visit) {
    for (const auto &staff : staves) {
        for (std::size_t sample = 0; sample < std::min(staff.x.size(), staff.y.size()); ++sample)
            for (const double y : staff.y[sample])
                if (std::isfinite(y))
                    visit(cv::Point2d(staff.x[sample], y));
        for (const auto &end : {staff.left, staff.right})
            if (end)
                visit(*end);
    }
}

std::optional<std::pair<double, int>> foldBesideMusic(const Document &document,
                                                      const std::vector<StaffTrace> &staves) {
    const cv::Size size = analysisSize(document);
    const double clearance = .005 * size.width, middle_row = (size.height - 1) / 2.;
    const auto found = foundPageFolds(document);
    for (const auto &fold : *found) {
        if (!stronglyObservedFold(fold))
            continue;
        const double column = foldColumn(fold, middle_row);
        if (!(column >= .32 * size.width && column <= .68 * size.width))
            continue;
        int music_side = 0;
        bool clear = true;
        eachStaffPoint(staves, [&](cv::Point2d point) {
            const double offset = fold.offset(point);
            const int side = offset < -clearance ? -1 : offset > clearance ? 1 : 0;
            clear = clear && side && (!music_side || side == music_side);
            music_side = music_side ? music_side : side;
        });
        if (clear && music_side)
            return std::pair{column, -music_side};
    }
    return std::nullopt;
}

std::optional<cv::Rect> savedPageRegion(const json &diagnostics, double ratio, cv::Size size) {
    const auto saved = diagnostics.find("source_region");
    if (saved == diagnostics.end() || !saved->is_array() || saved->size() != 4)
        return std::nullopt;
    std::array<int, 4> bounds{};
    for (std::size_t index = 0; index < bounds.size(); ++index) {
        const auto &value = saved->at(index);
        if (!value.is_number())
            return std::nullopt;
        const double scaled = value.get<double>() * ratio;
        if (!std::isfinite(scaled))
            return std::nullopt;
        const double extent = index % 2 == 0 ? size.width : size.height;
        bounds[index] = cvRound(std::clamp(scaled, 0., extent));
    }
    if (bounds[2] <= bounds[0] || bounds[3] <= bounds[1])
        return std::nullopt;
    return cv::Rect(bounds[0], bounds[1], bounds[2] - bounds[0], bounds[3] - bounds[1]);
}

bool sideBySide(const std::vector<std::vector<StaffTrace>> &pages) {
    std::vector<std::pair<double, double>> extents;
    for (const auto &staves : pages) {
        double first = std::numeric_limits<double>::max(), last = -first;
        for (const auto &staff : staves)
            if (!staff.x.empty()) {
                first = std::min(first, staff.x.front());
                last = std::max(last, staff.x.back());
            }
        extents.emplace_back(first, last);
    }
    const double overlap = std::min(extents[0].second, extents[1].second) -
                           std::max(extents[0].first, extents[1].first);
    const double narrower =
        std::min(extents[0].second - extents[0].first, extents[1].second - extents[1].first);
    return overlap <= narrower * .25;
}

constexpr const char *kStaffFamilies = "staff_families";

std::optional<double> familiesDivision(const Document &document,
                                       const std::vector<StaffTrace> &left,
                                       const std::vector<StaffTrace> &right) {
    const cv::Size size = analysisSize(document);
    double left_last = -std::numeric_limits<double>::infinity(),
           right_first = std::numeric_limits<double>::infinity();
    eachStaffPoint(left, [&](cv::Point2d point) { left_last = std::max(left_last, point.x); });
    eachStaffPoint(right, [&](cv::Point2d point) { right_first = std::min(right_first, point.x); });
    if (!std::isfinite(left_last) || !std::isfinite(right_first) || size.width < 2)
        return std::nullopt;
    const auto whole = [&](double column) {
        const int middle = regionsDividedAt(size, column)[1].x;
        return left_last < middle && right_first >= middle;
    };
    const double clearance = .005 * size.width, middle_row = (size.height - 1) / 2.;
    const auto found = foundPageFolds(document);
    for (const auto &fold : *found) {
        if (!stronglyObservedFold(fold))
            continue;
        const double column = foldColumn(fold, middle_row);
        if (!(column >= .32 * size.width && column <= .68 * size.width) || !whole(column))
            continue;
        bool clear = true;
        eachStaffPoint(
            left, [&](cv::Point2d point) { clear = clear && fold.offset(point) < -clearance; });
        eachStaffPoint(right,
                       [&](cv::Point2d point) { clear = clear && fold.offset(point) > clearance; });
        if (clear)
            return column;
    }
    const double middle = (left_last + right_first) / 2.;
    if (whole(middle))
        return middle;
    return std::nullopt;
}

void recordFamiliesRegion(json &diagnostics, cv::Size size, double column, std::size_t side) {
    recordRegion(diagnostics, regionsDividedAt(size, column)[side], side);
    diagnostics["spread_division"] = kStaffFamilies;
}

std::shared_ptr<Document> familiesDivided(const Document &document, std::size_t side) {
    const auto &pages = document.pages;
    if (pages.size() != 2 || pages[0].staves.empty() || pages[1].staves.empty() ||
        pages[0].model.diagnostics.contains("source_region") ||
        pages[1].model.diagnostics.contains("source_region"))
        return nullptr;
    const auto division = familiesDivision(document, pages[0].staves, pages[1].staves);
    if (!division)
        return nullptr;
    auto divided = std::make_shared<Document>(document);
    const auto size = analysisSize(document);
    auto &page = divided->pages[side];
    const auto facing = regionsDividedAt(size, *division)[1 - side];
    const auto record = [&](json &diagnostics) {
        recordFamiliesRegion(diagnostics, size, *division, side);
        diagnostics["facing_region"] = {facing.x, facing.y, facing.br().x, facing.br().y};
    };
    record(page.model.diagnostics);
    if (page.automatic_model)
        record(page.automatic_model->diagnostics);
    return divided;
}

std::optional<std::pair<cv::Rect, json>> pageRegion(const Document &document, std::size_t page,
                                                    double ratio, cv::Size size) {
    const auto &own = document.pages.at(page).model.diagnostics;
    if (own.contains("source_region")) {
        if (const auto region = savedPageRegion(own, ratio, size))
            return std::pair{*region, own};
        return std::nullopt;
    }
    if (document.pages.size() != 2)
        return std::nullopt;
    const auto &facing = document.pages[1 - page].model.diagnostics;
    if (const auto given = facing.find("facing_region"); given != facing.end())
        if (const auto region = savedPageRegion({{"source_region", *given}}, ratio, size))
            return std::pair{*region, facing};
    const auto beside = savedPageRegion(facing, ratio, size);
    if (!beside)
        return std::nullopt;
    const int from = page == 0 ? 0 : beside->br().x, to = page == 0 ? beside->x : size.width;
    if (to - from < 1)
        return std::nullopt;
    return std::pair{cv::Rect(from, 0, to - from, size.height), facing};
}
} // namespace

PageFold spreadDivision(const Document &document) {
    if (const auto meeting = recordedMeeting(document))
        return *meeting;
    const auto size = analysisSize(document);
    const auto left = pageRegion(document, 0, 1., size), right = pageRegion(document, 1, 1., size);
    if (left && right)
        return uprightLine((left->first.br().x + right->first.x) / 2., size);
    const auto between = facingPageAssignment(document.pages[0].model, document.pages[1].model);
    if (between.points.empty())
        return uprightLine((size.width - 1) / 2., size);
    PageFold line;
    line.points = {between.points.front(), between.points.back()};
    return line;
}

namespace {
std::optional<PageResult> familyFit(const Document &document, std::size_t page,
                                    const cv::Rect &region, const AnalysisOptions &options,
                                    const PipelineCallbacks &callbacks) {
    const auto &gray = document.gray;
    progress(callbacks, Message("Detecting printed staves…"));
    std::vector<std::vector<StaffTrace>> families;
    try {
        families = detectMusicPages(gray, 2, pageEnds(document));
    } catch (const NoMusicDetected &) {
        return std::nullopt;
    }
    if (families.size() != 2 || !sideBySide(families))
        return std::nullopt;
    auto &family = families[page];
    std::vector<double> columns;
    for (const auto &staff : family)
        columns.insert(columns.end(), staff.x.begin(), staff.x.end());
    if (columns.empty())
        return std::nullopt;
    const auto middle = columns.begin() + static_cast<std::ptrdiff_t>(columns.size() / 2);
    std::nth_element(columns.begin(), middle, columns.end());
    if (!(*middle >= region.x && *middle < region.br().x))
        return std::nullopt;
    auto fit = fitMusicPage(gray, std::move(family), options, callbacks, {}, focalPrior(document));
    fit.model.diagnostics["source_region"] = {region.x, region.y, region.br().x, region.br().y};
    return fit;
}

} // namespace
} // namespace detail

Document openDocument(const std::filesystem::path &source, const AnalysisOptions &options,
                      const PipelineCallbacks &callbacks, std::size_t source_frame) {
    detail::checkCancelled(callbacks);
    auto image = readImage(source, source_frame, options.orientation, nullptr,
                           [&] { detail::checkCancelled(callbacks); });
    return openDocument(std::move(image), source, options, callbacks, source_frame);
}
Document openDocument(InputImage image, const std::filesystem::path &source,
                      const AnalysisOptions &options, const PipelineCallbacks &callbacks,
                      std::size_t source_frame) {
    detail::checkCancelled(callbacks);
    if (image.bgr.empty() || source_frame >= image.source_frame_count)
        throw std::invalid_argument("invalid decoded source image");
    if (image.damaged && callbacks.warning)
        callbacks.warning(Message("Image appears corrupted.").about(source.filename().u8string()));
    Document document;
    document.source_path = source;
    document.source_frame = source_frame;
    document.image = std::move(image);
    document.options = options;
    document.source_frame_count = document.image.source_frame_count;
    auto analysed = reanalyzeDocument(document, options, callbacks);
    if (callbacks.warning)
        if (const auto unloaded = detail::unloadedCropModels())
            callbacks.warning(*unloaded);
    return analysed;
}
Document reanalyzeDocument(const Document &source, const AnalysisOptions &requested,
                           const PipelineCallbacks &callbacks) {
    using namespace detail;
    checkCancelled(callbacks);
    const auto options = fittingOptions(requested);
    if (options.page_count && *options.page_count != 1 && *options.page_count != 2)
        throw std::invalid_argument("page count must be automatic, one or two");
    Document document;
    document.source_path = source.source_path;
    document.source_frame = source.source_frame;
    document.source_frame_count = source.source_frame_count;
    if (source.options.orientation != options.orientation) {
        document.image = readImage(source.source_path, source.source_frame, options.orientation,
                                   nullptr, [&] { checkCancelled(callbacks); });
        readDecodedFingerprints(document.image, document.source_path);
    } else {
        document.image = sourceImage(source);
    }
    document.options = requested;
    checkCancelled(callbacks);
    prepareAnalysis(document);
    const auto &gray = document.gray;
    auto &assessment = document.assessment;
    auto &fits = document.pages;
    const auto finish = [&] {
        if (fits.size() == 2 && !document.options.boundary && !recordedMeeting(document)) {
            const double column = foldColumn(spreadDivision(document), (gray.rows - 1) / 2.);
            const auto ends = pageEnds(document, column);
            if (std::none_of(ends.begin(), ends.end(), [&](const PageFold &fold) {
                    return dividesAt(fold, column, gray.size());
                })) {
                const auto meeting = meetingBetweenPrint(gray, column);
                for (auto &page : fits)
                    recordMeeting(page.model.diagnostics, meeting);
            }
        }
        for (auto &page : fits) {
            page.model.diagnostics["input_quarter_turns"] = document.image.automatic_quarter_turns;
            if (corrects(options))
                finishFit(document, page, options);
        }
        checkCancelled(callbacks);
    };
    if (std::min(gray.cols, gray.rows) < 2)
        document.options.boundary.reset();
    if (auto &boundary = document.options.boundary) {
        if (boundary->points.empty())
            boundary = boundaryAt(document, likelyBoundary(document));
        assessment = corrects(options)
                         ? assessContent(gray)
                         : json{{"action", "passthrough"}, {"reason", kNoAutoCorrection}};
        std::vector<PageResult> pages(2);
        std::mutex callback_mutex;
        const auto shared = serializedCallbacks(callbacks, callback_mutex);
        parallelTasks(
            2, [&](int side) { pages[side] = fitBesideBoundary(document, side, options, shared); });
        fits = std::move(pages);
        finish();
        return document;
    }
    if (!corrects(options)) {
        assessment = {{"action", "passthrough"}, {"reason", kNoAutoCorrection}};
        fits.push_back(uncorrectedFit(gray.size()));
        fits.back().model.diagnostics["input_quarter_turns"] =
            document.image.automatic_quarter_turns;
        checkCancelled(callbacks);
        return document;
    }
    const bool single_pixel_tiff = singlePixelTiff(document);
    assessment = assessContent(gray);
    const auto small =
        document.analysis_scale == 1. ? lowResolutionPages(gray) : std::vector<cv::Rect>{};
    if (!single_pixel_tiff && !small.empty() && options.music != true &&
        (!options.page_count || *options.page_count == int(small.size()))) {
        assessment["action"] = "passthrough";
        for (const auto &region : small) {
            auto fit = unwarpedFit(gray.size());
            if (small.size() == 2) {
                recordRegion(fit.model.diagnostics, region, fits.size());
                const double angle = smallPrintAngle(gray(region));
                if (angle != 0.) {
                    auto &m = fit.model;
                    const double c = std::cos(angle), s = std::sin(angle);
                    m.rotation = {c, -s, 0., s, c, 0., 0., 0., 1.};
                    m.diagnostics["camera_rotation"] = {0., 0., angle};
                    m.diagnostics["geometry"] = "rotation";
                    m.diagnostics["mode"] = "document";
                    assessment["action"] = "analyze";
                    m.rebuild();
                }
            }
            fit.model.diagnostics["low_resolution_print"] = true;
            fits.push_back(std::move(fit));
        }
        finish();
        return document;
    }
    if (single_pixel_tiff) {
        assessment["action"] = "passthrough";
        fits.push_back(unwarpedFit(gray.size()));
    } else if (assessment["action"] == "passthrough" && options.music != true &&
               options.page_count != 2) {
        std::optional<DocumentFit> heading;
        if (assessment.value("reason", "") == "insufficient_foreground_geometry")
            heading = fitIsolatedHeading(gray, [&] { checkCancelled(callbacks); });
        if (heading) {
            assessment["action"] = "analyze";
            assessment["reason"] = nullptr;
            fits.push_back({{},
                            std::move(heading->first),
                            std::move(heading->second),
                            {},
                            std::nullopt,
                            std::nullopt});
        } else
            fits.push_back(unwarpedFit(gray.size()));
    }
    if (options.page_count != 1 && !single_pixel_tiff) {
        if (auto spread =
                fitSpreadRegions(document, detectBoundPageRegions(gray), options, callbacks))
            fits = std::move(*spread);
    }
    if (fits.empty() && options.music != false) {
        progress(callbacks, Message("Detecting printed staves…"));
        try {
            auto pages = detectMusicPages(gray, options.page_count, pageEnds(document));
            std::optional<std::vector<PageResult>> spread;
            const bool side_by_side = pages.size() == 2 && sideBySide(pages);
            if (pages.size() == 2 && !side_by_side)
                spread = fitSpreadRegions(document, splitAtFold(gray), options, callbacks);
            if (pages.size() == 1 && !options.page_count)
                if (const auto fold = foldBesideMusic(document, pages.front());
                    fold && facingLeafAtFold(gray, fold->first, fold->second))
                    spread = fitSpreadRegions(document, regionsDividedAt(gray.size(), fold->first),
                                              options, callbacks);
            if (spread) {
                fits = std::move(*spread);
            } else if (pages.size() == 1 && options.music != true && pages.front().size() <= 4 &&
                       std::none_of(pages.front().begin(), pages.front().end(),
                                    [&](const StaffTrace &staff) {
                                        return !staff.x.empty() &&
                                               staff.x.back() - staff.x.front() > .62 * gray.cols;
                                    }) &&
                       denseFramedPrint(gray) && bilevelPixels(sourceImage(document).bgr)) {
                fits.push_back(unwarpedFit(gray.size()));
                fits.back().model.diagnostics["framed_print"] = true;
            } else if (pages.size() == 1) {
                fits.push_back(fitPageWithStaves(gray, std::move(pages.front()), options,
                                                 document.image.script, callbacks, std::nullopt,
                                                 focalPrior(document)));
            } else {
                const auto division =
                    side_by_side ? familiesDivision(document, pages[0], pages[1]) : std::nullopt;
                fits.resize(pages.size());
                std::vector<std::vector<StaffTrace>> facing(pages.size());
                for (std::size_t page = 0; page < pages.size(); ++page)
                    for (std::size_t other = 0; other < pages.size(); ++other)
                        if (other != page)
                            facing[page].insert(facing[page].end(), pages[other].begin(),
                                                pages[other].end());
                std::mutex callback_mutex;
                const auto shared = serializedCallbacks(callbacks, callback_mutex);
                std::vector<std::exception_ptr> failures(pages.size());
                parallelTasks(static_cast<int>(pages.size()), [&](int index) {
                    try {
                        fits[index] = fitMusicPage(gray, std::move(pages[index]), options, shared,
                                                   facing[index], focalPrior(document));
                    } catch (const Error &error) {
                        failures[index] = std::current_exception();
                        fits[index] = unwarpedFit(gray.size());
                        fits[index].model.diagnostics["music_fit_failure"] =
                            error.message().english();
                    }
                });
                if (std::all_of(failures.begin(), failures.end(),
                                [](const std::exception_ptr &failure) { return bool(failure); }))
                    std::rethrow_exception(failures.front());
                if (division)
                    for (std::size_t side = 0; side < 2; ++side) {
                        recordFamiliesRegion(fits[side].model.diagnostics, gray.size(), *division,
                                             side);
                        if (failures[side])
                            setRegionReference(fits[side].model,
                                               regionsDividedAt(gray.size(), *division)[side]);
                    }
            }
        } catch (const SecondMusicPageNotDetected &single) {
            const auto fold = foldBesideMusic(document, single.staves);
            const auto spread = fitSpreadRegions(
                document, fold ? regionsDividedAt(gray.size(), fold->first) : splitAtFold(gray),
                options, callbacks);
            if (spread)
                fits = std::move(*spread);
            else if (options.music == true)
                throw;
        } catch (const NoMusicDetected &) {
            if (options.music == true)
                throw;
            fits.clear();
        }
    }
    if (fits.empty()) {
        progress(callbacks,
                 Message("Estimating document geometry from text, rectangles and edges…"));
        try {
            const auto preserve_region = [&](const cv::Rect &region) {
                auto page = unwarpedFit(gray.size());
                setRegionReference(page.model, region);
                page.model.diagnostics["reason"] = "insufficient_foreground_geometry";
                page.model.diagnostics["source_region"] = {region.x, region.y, region.br().x,
                                                           region.br().y};
                return std::move(page.model);
            };
            auto documents = fitDocumentPages(
                gray, options.page_count, options.crinkled, [&] { checkCancelled(callbacks); },
                preserve_region, document.image.script);
            if (documents.size() == 1 && options.correction == Correction::Full &&
                options.crinkled.value_or(true)) {
                fitMixedDirections(documents.front(), document.analysis_bgr,
                                   [&] { checkCancelled(callbacks); });
                if (!options.boundary)
                    refineSheetOutline(documents.front(), document.analysis_bgr, gray,
                                       options.crinkled, [&] { checkCancelled(callbacks); });
                alignPairedFrame(documents.front(), document.analysis_bgr,
                                 [&] { checkCancelled(callbacks); });
            }
            for (auto &[model, evidence] : documents) {
                std::optional<DocumentEvidence> observations;
                if (model.diagnostics.value("mode", "") != "passthrough")
                    observations = std::move(evidence);
                fits.push_back({{},
                                std::move(model),
                                std::move(observations),
                                {},
                                std::nullopt,
                                std::nullopt});
            }
        } catch (const InsufficientDocumentGeometry &) {
            if (options.page_count != 2) {
                assessment["action"] = "passthrough";
                assessment["reason"] = "insufficient_foreground_geometry";
                fits.push_back(unwarpedFit(gray.size()));
            }
        }
    }
    if (!options.page_count && !options.boundary && options.music != true && fits.size() == 1 &&
        fits.front().staves.empty() &&
        fits.front().model.diagnostics.value("mode", "") == "document") {
        if (const auto fold = foldBetweenTextBlocks(document.analysis_bgr))
            if (auto both = fitSpreadRegions(document, regionsDividedAt(gray.size(), *fold),
                                             options, callbacks))
                fits = std::move(*both);
    }
    if (options.page_count == 2 && fits.size() != 2 && !single_pixel_tiff) {
        auto spread = fitSpreadRegions(document, splitAtFold(gray), options, callbacks);
        if (!spread)
            throw Error("Facing pages were not detected in the source image.");
        fits = std::move(*spread);
    }
    finish();
    return document;
}

std::vector<NonMusicLine> detail::nonMusicLines(const cv::Mat &gray,
                                                const std::vector<StaffTrace> &staves,
                                                bool include_rules) {
    std::vector<StaffBand> bands;
    for (const auto &staff : staves)
        if (staff.spacing() > 0. && staff.x.size() >= 2)
            bands.emplace_back(staff);
    return detectNonMusicLines(
        gray,
        [&](cv::Point2d point) {
            return std::any_of(bands.begin(), bands.end(),
                               [&](const auto &band) { return band.contains(point); });
        },
        include_rules);
}

namespace {
using detail::exportPages;
void validateProjectImage(const ProjectImage &image, std::size_t page) {
    if (!image.document || page >= image.document->pages.size())
        throw std::out_of_range("project page is out of range");
    if (!image.page_enabled.empty() && image.page_enabled.size() != image.document->pages.size())
        throw std::invalid_argument("project page enable settings do not match page count");
}
void initializePageSettings(ProjectImage &image) {
    validateProjectImage(image, image.page);
    const auto count = image.document->pages.size();
    image.page_rendering.resize(count, image.rendering);
    image.page_analysis.resize(count, image.document->options);
    image.page_enabled.resize(count, true);
}
std::optional<PageModeState> &modeCache(ProjectImage &image, std::size_t count) {
    if (count != 1 && count != 2)
        throw std::invalid_argument("page count must be one or two");
    return count == 1 ? image.one_page : image.two_page;
}
void keepMode(ProjectImage &image) {
    const auto &document = *image.document;
    (document.options.boundary ? image.manual_pages : modeCache(image, document.pages.size())) =
        static_cast<const PageModeState &>(image);
}
void choosePages(ProjectImage &image, const AnalysisOptions &chosen) {
    image.document = std::make_shared<Document>(*image.document);
    copyPagesChoice(image.document->options, chosen);
    for (auto &options : image.page_analysis)
        copyPagesChoice(options, chosen);
}
void scaleJsonCoordinates(nlohmann::json &value, double ratio) {
    if (value.is_number())
        value = value.get<double>() * ratio;
    else if (value.is_array())
        for (auto &item : value)
            scaleJsonCoordinates(item, ratio);
}
void scalePixelMetrics(nlohmann::json &value, double ratio) {
    if (value.is_object()) {
        for (auto entry = value.begin(); entry != value.end(); ++entry) {
            const auto &key = entry.key();
            if (key.size() >= 3 && key.compare(key.size() - 3, 3, "_px") == 0)
                scaleJsonCoordinates(entry.value(), ratio);
            else
                scalePixelMetrics(entry.value(), ratio);
        }
    } else if (value.is_array())
        for (auto &item : value)
            scalePixelMetrics(item, ratio);
}
void normalizeAnalysisFrame(PageResult &page, double ratio, double fitted_scale, int fitted_size) {
    auto &model = page.model;
    model.focal *= ratio;
    model.principal *= ratio;
    model.pixel_scale *= ratio;
    model.sampling_floor *= ratio;
    model.rebuild();
    for (auto &staff : page.staves) {
        for (double &x : staff.x)
            x *= ratio;
        for (auto &row : staff.y)
            for (double &y : row)
                y *= ratio;
        if (staff.left)
            *staff.left *= ratio;
        if (staff.right)
            *staff.right *= ratio;
    }
    const auto scalePoints = [ratio](std::vector<cv::Point2d> &points) {
        for (auto &point : points)
            point *= ratio;
    };
    if (page.evidence) {
        for (auto &line : page.evidence->text_baselines)
            scalePoints(line);
        for (auto &[name, line] : page.evidence->page_edges)
            scalePoints(line);
        for (auto &[name, line] : page.evidence->physical_page_edges)
            scalePoints(line);
        for (auto &line : page.evidence->reference_lines)
            scalePoints(line.points);
    }
    auto &diagnostics = model.diagnostics;
    scalePixelMetrics(diagnostics, ratio);
    for (const char *key : {"principal", "source_region", "rejected_endpoints"})
        if (diagnostics.contains(key))
            scaleJsonCoordinates(diagnostics[key], ratio);
    if (diagnostics.contains("vertical_rules"))
        for (auto &rule : diagnostics["vertical_rules"])
            scaleJsonCoordinates(rule["points"], ratio);
    if (diagnostics.contains("measured_rectangle_endpoints"))
        for (auto &endpoint : diagnostics["measured_rectangle_endpoints"])
            for (const char *key : {"original", "measured_rule_crossing"})
                scaleJsonCoordinates(endpoint[key], ratio);
    diagnostics["analysis_coordinate_conversion"] = {{"fitted_analysis_size", fitted_size},
                                                     {"fitted_analysis_scale", fitted_scale},
                                                     {"scale_to_document_analysis", ratio}};
}
void uncorrectImage(ProjectImage &image, std::size_t page, const AnalysisOptions &options,
                    const PipelineCallbacks &callbacks) {
    auto replacement = image;
    initializePageSettings(replacement);
    const auto &before = *image.document;
    const bool one_page = before.pages.size() == 1;
    std::shared_ptr<Document> document;
    if (options.orientation != before.options.orientation) {
        document = std::make_shared<Document>(reanalyzeDocument(before, options, callbacks));
        releasePixels(*document);
        replacement.one_page.reset();
        replacement.two_page.reset();
        replacement.manual_pages.reset();
    } else {
        document = std::make_shared<Document>(before);
        document->options = options;
        document->options.analysis_size = before.options.analysis_size;
        document->assessment = {{"action", "passthrough"}, {"reason", detail::kNoAutoCorrection}};
        auto uncorrected = detail::uncorrectedFit(analysisSize(before));
        uncorrected.model.diagnostics["input_quarter_turns"] = before.image.automatic_quarter_turns;
        if (one_page) {
            uncorrected.folds = before.pages[0].folds;
            uncorrected.custom_crop = detail::followedCrop(before, before.pages[0], uncorrected);
        }
        document->pages = {std::move(uncorrected)};
    }
    document->pages[0].custom_crop_active = one_page && before.pages[0].custom_crop_active;
    bool enabled = false;
    for (std::size_t other = 0; other < before.pages.size(); ++other)
        enabled = enabled || replacement.pageEnabled(other);
    const auto rendering = replacement.page_rendering[page];
    replacement.document = std::move(document);
    replacement.page = 0;
    replacement.rendering = rendering;
    replacement.page_rendering = {rendering};
    replacement.page_analysis = {options};
    replacement.page_enabled = {enabled};
    detail::checkCancelled(callbacks);
    image = std::move(replacement);
}
void correctImageAgain(ProjectImage &image, const AnalysisOptions &options,
                       const PipelineCallbacks &callbacks) {
    auto replacement = image;
    initializePageSettings(replacement);
    const auto &before = *image.document;
    const bool reoriented = options.orientation != before.options.orientation;
    auto analyzed = std::make_shared<Document>(reanalyzeDocument(before, options, callbacks));
    releasePixels(*analyzed);
    const auto count = analyzed->pages.size();
    const auto &old = before.pages[0];
    if (count == 1) {
        auto &corrected = analyzed->pages[0];
        if (!reoriented && analyzed->analysis_scale == before.analysis_scale) {
            corrected.folds = old.folds;
            corrected.custom_crop = detail::followedCrop(*analyzed, old, corrected);
        }
        corrected.custom_crop_active = old.custom_crop_active;
    }
    if (reoriented) {
        replacement.one_page.reset();
        replacement.two_page.reset();
        replacement.manual_pages.reset();
    }
    const auto rendering = replacement.page_rendering[0];
    const bool enabled = replacement.pageEnabled(0);
    replacement.document = std::move(analyzed);
    replacement.page = 0;
    replacement.rendering = rendering;
    replacement.page_rendering.assign(count, rendering);
    replacement.page_analysis.assign(count, options);
    replacement.page_enabled.assign(count, enabled);
    detail::checkCancelled(callbacks);
    image = std::move(replacement);
}
void uncorrectPage(ProjectImage &image, std::size_t page, const AnalysisOptions &options,
                   const PipelineCallbacks &callbacks) {
    auto replacement = image;
    initializePageSettings(replacement);
    const auto &before = *image.document;
    const auto &old = before.pages[page];
    const auto size = analysisSize(before);
    auto uncorrected = detail::uncorrectedFit(size);
    auto &diagnostics = uncorrected.model.diagnostics;
    const auto located = detail::pageRegion(before, page, 1., size);
    const auto region =
        located ? located->first : detail::regionsDividedAt(size, size.width / 2.)[page];
    detail::setRegionReference(uncorrected.model, region);
    diagnostics["source_region"] = {region.x, region.y, region.br().x, region.br().y};
    diagnostics["page_side"] = page == 0 ? "left" : "right";
    if (located && located->second.contains("spread_division"))
        diagnostics["spread_division"] = located->second.at("spread_division");
    if (old.model.diagnostics.contains("facing_region"))
        diagnostics["facing_region"] = old.model.diagnostics.at("facing_region");
    diagnostics["input_quarter_turns"] = before.image.automatic_quarter_turns;
    uncorrected.folds = old.folds;
    uncorrected.custom_crop = detail::followedCrop(before, old, uncorrected);
    uncorrected.custom_crop_active = old.custom_crop_active;
    auto document = std::make_shared<Document>(before);
    detail::replacePageAlone(*document, page, std::move(uncorrected));
    replacement.document = std::move(document);
    replacement.page_analysis[page] = options;
    copyPagesChoice(replacement.page_analysis[page], replacement.document->options);
    detail::checkCancelled(callbacks);
    image = std::move(replacement);
}
void applyOwnAnalysis(ProjectImage &image, const AnalysisOptions &base,
                      const PipelineCallbacks &callbacks) {
    for (std::size_t page = 0; page < image.document->pages.size(); ++page) {
        const auto own = image.page_analysis[page];
        if (own.music != base.music || own.crinkled != base.crinkled ||
            own.analysis_size != base.analysis_size || own.correction != base.correction)
            reanalyzeProjectPage(image, page, own, callbacks);
    }
    image.document = std::make_shared<Document>(*image.document);
    for (auto &fitted : image.document->pages)
        fitted.seen_by_facing.reset();
    releasePixels(*image.document);
}
} // namespace

RenderOptions &ProjectImage::renderOptions(std::size_t index) {
    validateProjectImage(*this, index);
    initializePageSettings(*this);
    return page_rendering[index];
}
const RenderOptions &ProjectImage::renderOptions(std::size_t index) const {
    validateProjectImage(*this, index);
    return index < page_rendering.size() ? page_rendering[index] : rendering;
}
AnalysisOptions &ProjectImage::analysisOptions(std::size_t index) {
    validateProjectImage(*this, index);
    initializePageSettings(*this);
    return page_analysis[index];
}
const AnalysisOptions &ProjectImage::analysisOptions(std::size_t index) const {
    validateProjectImage(*this, index);
    return index < page_analysis.size() ? page_analysis[index] : document->options;
}

bool ProjectImage::pageEnabled(std::size_t index) const {
    validateProjectImage(*this, index);
    return page_enabled.empty() || page_enabled[index];
}

void ProjectImage::setPageEnabled(std::size_t index, bool enabled) {
    validateProjectImage(*this, index);
    page_enabled.resize(document->pages.size(), true);
    page_enabled[index] = enabled;
}

void setLayerCrops(ProjectImage &image, bool layer_crops) {
    const auto set = [layer_crops](PageModeState &mode) {
        mode.rendering.layer_crops = layer_crops;
        for (auto &rendering : mode.page_rendering)
            rendering.layer_crops = layer_crops;
    };
    set(image);
    if (image.one_page)
        set(*image.one_page);
    if (image.two_page)
        set(*image.two_page);
}
void setLayerCrops(Project &project, bool layer_crops) {
    project.layer_crops = layer_crops;
    for (auto &image : project.images)
        setLayerCrops(image, layer_crops);
}

bool correctsWholeImage(const ProjectImage &image, std::size_t page,
                        const AnalysisOptions &options) {
    validateProjectImage(image, page);
    const auto &document = *image.document;
    if (options.orientation != document.options.orientation)
        return true;
    return document.pages.size() == 1 && (!corrects(options) || !corrects(document.options));
}

void reanalyzeProjectPage(ProjectImage &image, std::size_t page, const AnalysisOptions &options,
                          const PipelineCallbacks &callbacks) {
    validateProjectImage(image, page);
    const bool spread = image.document->pages.size() == 2;
    if (!spread && !corrects(options)) {
        detail::checkCancelled(callbacks);
        uncorrectImage(image, page, options, callbacks);
        return;
    }
    if (!spread && !corrects(image.document->options)) {
        detail::checkCancelled(callbacks);
        correctImageAgain(image, options, callbacks);
        return;
    }
    detail::checkCancelled(callbacks);
    auto forced = options;
    forced.page_count = static_cast<int>(image.document->pages.size());
    forced.boundary = image.document->options.boundary;
    if (options.orientation != image.document->options.orientation) {
        auto replacement = image;
        initializePageSettings(replacement);
        auto base = forced;
        if (spread) {
            base = image.document->options;
            base.orientation = options.orientation;
            base.page_count = forced.page_count;
        }
        replacement.document =
            std::make_shared<Document>(reanalyzeDocument(*image.document, base, callbacks));
        for (std::size_t other = 0;
             other < replacement.document->pages.size() && other < image.document->pages.size();
             ++other)
            replacement.document->pages[other].custom_crop_active =
                image.document->pages[other].custom_crop_active;
        replacement.one_page.reset();
        replacement.two_page.reset();
        replacement.manual_pages.reset();
        replacement.page_analysis[page] = options;
        for (auto &settings : replacement.page_analysis) {
            settings.orientation = options.orientation;
            copyPagesChoice(settings, replacement.document->options);
        }
        applyOwnAnalysis(replacement, base, callbacks);
        image = std::move(replacement);
        return;
    }
    if (!corrects(options)) {
        detail::checkCancelled(callbacks);
        uncorrectPage(image, page, options, callbacks);
        return;
    }
    if (auto divided = detail::familiesDivided(*image.document, page)) {
        auto upgraded = image;
        upgraded.document = std::move(divided);
        reanalyzeProjectPage(upgraded, page, options, callbacks);
        auto document = std::make_shared<Document>(*upgraded.document);
        detail::keepSeenByFacing(*image.document, page, document->pages[page]);
        upgraded.document = std::move(document);
        image = std::move(upgraded);
        return;
    }
    const auto &old = image.document->pages[page];
    const auto fitting = detail::fittingOptions(options);
    Document analyzed;
    std::optional<std::pair<cv::Rect, nlohmann::json>> located;
    if (spread) {
        analyzed = *image.document;
        analyzed.options = forced;
        detail::checkCancelled(callbacks);
        detail::prepareAnalysis(analyzed);
        located = detail::pageRegion(*image.document, page,
                                     analyzed.analysis_scale / image.document->analysis_scale,
                                     analyzed.gray.size());
    }
    if (forced.boundary) {
        auto &refitted = analyzed.pages[page];
        refitted = detail::fitBesideBoundary(analyzed, page, fitting, callbacks);
        refitted.model.diagnostics["input_quarter_turns"] = analyzed.image.automatic_quarter_turns;
        detail::finishFit(analyzed, refitted, options);
    } else if (located) {
        const auto &region = located->first;
        const auto &divided = located->second;
        auto &refitted = analyzed.pages[page];
        const auto division = divided.find("spread_division");
        const bool families = division != divided.end() && *division == detail::kStaffFamilies;
        std::optional<PageResult> family;
        if (families && options.music != false)
            family = detail::familyFit(analyzed, page, region, fitting, callbacks);
        if (family) {
            refitted = std::move(*family);
        } else {
            try {
                refitted = detail::analyzePageRegion(
                    analyzed.gray, region, fitting, analyzed.image.script, callbacks,
                    detail::pageEnds(analyzed, page == 0 ? region.br().x : region.x));
            } catch (const NoMusicDetected &missing) {
                if (image.document->pages[1 - page].staves.empty())
                    throw;
                refitted = detail::analyzedWithoutMusic(analyzed.gray, region, fitting,
                                                        analyzed.image.script, missing, callbacks);
            }
        }
        refitted.model.diagnostics["page_side"] = page == 0 ? "left" : "right";
        if (families)
            refitted.model.diagnostics["spread_division"] = detail::kStaffFamilies;
        if (const auto given = old.model.diagnostics.find("facing_region");
            given != old.model.diagnostics.end())
            refitted.model.diagnostics["facing_region"] = *given;
        refitted.model.diagnostics["input_quarter_turns"] = analyzed.image.automatic_quarter_turns;
        detail::finishFit(analyzed, refitted, options);
    } else {
        analyzed = reanalyzeDocument(*image.document, forced, callbacks);
    }
    if (analyzed.pages.size() != image.document->pages.size())
        throw std::runtime_error("per-page analysis changed the page count");
    if (analyzed.analysis_scale != image.document->analysis_scale)
        normalizeAnalysisFrame(analyzed.pages[page],
                               image.document->analysis_scale / analyzed.analysis_scale,
                               analyzed.analysis_scale, options.analysis_size);
    auto replacement = image;
    initializePageSettings(replacement);
    replacement.document = std::make_shared<Document>(*image.document);
    auto refitted = std::move(analyzed.pages[page]);
    refitted.folds = old.folds;
    refitted.custom_crop_active = old.custom_crop_active;
    if (detail::withoutAutoCorrection(old))
        refitted.custom_crop = detail::followedCrop(*image.document, old, refitted);
    detail::replacePageAlone(*replacement.document, page, std::move(refitted));
    if (replacement.document->pages.size() == 1)
        replacement.document->assessment = std::move(analyzed.assessment);
    replacement.page_analysis[page] = options;
    copyPagesChoice(replacement.page_analysis[page], replacement.document->options);
    detail::checkCancelled(callbacks);
    image = std::move(replacement);
}

void switchImagePageMode(ProjectImage &image, std::optional<int> count,
                         const PipelineCallbacks &callbacks) {
    validateProjectImage(image, image.page);
    if (count && *count != 1 && *count != 2)
        throw std::invalid_argument("page count must be automatic, one or two");
    detail::checkCancelled(callbacks);
    auto replacement = image;
    initializePageSettings(replacement);
    AnalysisOptions chosen;
    chosen.page_count = count;
    if (image.document->pages.size() == 1 && !corrects(image.document->options)) {
        choosePages(replacement, chosen);
        image = std::move(replacement);
        return;
    }
    keepMode(replacement);
    std::shared_ptr<Document> analyzed;
    std::size_t resolved = count ? static_cast<std::size_t>(*count) : 0;
    if (!count || !modeCache(replacement, resolved)) {
        auto options = replacement.analysisOptions(replacement.page);
        copyPagesChoice(options, chosen);
        analyzed =
            std::make_shared<Document>(reanalyzeDocument(*image.document, options, callbacks));
        resolved = analyzed->pages.size();
    }
    auto &cached = modeCache(replacement, resolved);
    if (cached) {
        static_cast<PageModeState &>(replacement) = *cached;
        choosePages(replacement, chosen);
    } else {
        const auto rendering = replacement.renderOptions(replacement.page);
        releasePixels(*analyzed);
        replacement.document = std::move(analyzed);
        replacement.rendering = rendering;
        replacement.page = std::min(replacement.page, resolved - 1);
        replacement.page_rendering.assign(resolved, rendering);
        replacement.page_analysis.assign(resolved, replacement.document->options);
        replacement.page_enabled.assign(resolved, true);
    }
    detail::checkCancelled(callbacks);
    image = std::move(replacement);
}

void divideImage(ProjectImage &image, const PageBoundary &requested,
                 const PipelineCallbacks &callbacks) {
    validateProjectImage(image, image.page);
    detail::checkCancelled(callbacks);
    const auto &before = *image.document;
    const bool pair = before.pages.size() == 2;
    auto replacement = image;
    initializePageSettings(replacement);
    auto boundary = requested;
    if (boundary.points.empty()) {
        if (before.options.boundary)
            return;
        if (image.manual_pages) {
            keepMode(replacement);
            static_cast<PageModeState &>(replacement) = *image.manual_pages;
            image = std::move(replacement);
            return;
        }
        boundary = detail::boundaryAt(before, pair ? detail::meetingLine(before, image.page)
                                                   : detail::likelyBoundary(before));
    }
    if (!before.options.boundary)
        keepMode(replacement);
    replacement.manual_pages.reset();
    AnalysisOptions chosen;
    setPagesChoice(chosen, kManualPages, boundary);
    std::vector<std::optional<std::vector<BoundingFold>>> folds(2);
    if (pair)
        for (std::size_t page = 0; page < 2; ++page)
            if (auto &own = folds[page] = before.pages[page].folds)
                if (const auto dividing = detail::dividingFold(before, page, *own))
                    own->erase(own->begin() + static_cast<std::ptrdiff_t>(*dividing));
    if (boundaryMovesFreely(before, boundary)) {
        choosePages(replacement, chosen);
    } else {
        auto base = pair ? before.options : replacement.page_analysis[0];
        copyPagesChoice(base, chosen);
        auto divided = std::make_shared<Document>(reanalyzeDocument(before, base, callbacks));
        for (std::size_t page = 0; page < 2; ++page)
            divided->pages[page].custom_crop_active =
                before.pages[pair ? page : 0].custom_crop_active;
        replacement.document = std::move(divided);
        if (!pair) {
            replacement.page_rendering.resize(2, replacement.page_rendering[0]);
            replacement.page_analysis.resize(2, base);
            replacement.page_enabled.resize(2, replacement.page_enabled[0]);
        }
        for (auto &options : replacement.page_analysis)
            copyPagesChoice(options, chosen);
        applyOwnAnalysis(replacement, base, callbacks);
    }
    auto &document = *replacement.document;
    for (std::size_t page = 0; page < 2; ++page) {
        auto &fit = document.pages[page];
        fit.folds = std::move(folds[page]);
        const auto region =
            detail::regionBeside(*detail::userBoundary(document, page), analysisSize(document));
        detail::recordRegion(fit.model.diagnostics, region, page);
        if (fit.automatic_model)
            detail::recordRegion(fit.automatic_model->diagnostics, region, page);
    }
    detail::checkCancelled(callbacks);
    image = std::move(replacement);
}

void deleteBoundary(ProjectImage &image, const PipelineCallbacks &callbacks) {
    validateProjectImage(image, image.page);
    if (image.document->options.boundary)
        switchImagePageMode(image, std::nullopt, callbacks);
    image.manual_pages.reset();
}

std::vector<ExportedPage> exportProjectImage(const ProjectImage &image,
                                             const std::filesystem::path &output,
                                             const std::filesystem::path &diagnostics,
                                             const PipelineCallbacks &callbacks,
                                             const std::filesystem::path &published) {
    validateProjectImage(image, image.page);
    std::vector<RenderOptions> rendering;
    std::vector<AnalysisOptions> analysis;
    for (std::size_t page = 0; page < image.document->pages.size(); ++page) {
        rendering.push_back(image.renderOptions(page));
        analysis.push_back(image.analysisOptions(page));
    }
    return exportPages(*image.document, output, rendering, analysis, diagnostics, callbacks,
                       image.page_enabled, true, published);
}
} // namespace dewarper
