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
        for (const auto &rule : detectVerticalRules(gray, staves)) {
            rules.push_back(rule.points);
            observations.push_back({{"points", points(rule.points)},
                                    {"confidence", rule.confidence},
                                    {"kind", rule.kind}});
        }
        lines = pageLines(gray, staves, facing);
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
        if (heights[i] - heights[i - 1] >= 1.)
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
    auto lines = detail::nonMusicLines(gray, music);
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

void validateRenderOptions(const RenderOptions &options) {
    if (options.width && *options.width < 8)
        throw std::invalid_argument("width must be at least 8");
    if (!std::isfinite(options.height) || options.height <= 0)
        throw std::invalid_argument("height must be a finite number greater than zero");
    if (!std::isfinite(options.scale) || options.scale <= 0)
        throw std::invalid_argument("scale must be a finite number greater than zero");
    if (!validCrop(options.crop))
        throw std::invalid_argument("crop must be empty, tight, loose, content or content-layer");
    if (!validCropBackground(options.crop_background))
        throw std::invalid_argument(
            "crop background must be transparent, paper, white, photographed or #RRGGBB");
}
bool singlePixelTiff(const Document &document) {
    if (sourceSize(document) != cv::Size(1, 1) || document.source_frame_count != 1)
        return false;
    std::ifstream input(document.source_path, std::ios::binary);
    unsigned char header[4]{};
    input.read(reinterpret_cast<char *>(header), 4);
    return input.gcount() == 4 && ((header[0] == 'I' && header[1] == 'I' &&
                                    (header[2] == 42 || header[2] == 43) && header[3] == 0) ||
                                   (header[0] == 'M' && header[1] == 'M' && header[2] == 0 &&
                                    (header[3] == 42 || header[3] == 43)));
}
bool pageCropped(const PageResult &page, const RenderOptions &options) {
    return page.custom_crop_active ? page.custom_crop.has_value() : !options.crop.empty();
}
bool passthroughGrid(const Document &document) {
    return singlePixelTiff(document) ||
           (document.pages.size() == 1 &&
            document.pages.front().model.diagnostics.value("mode", "") == "passthrough" &&
            !PageProjection(document.pages.front()).hasEdits());
}
bool directPassthrough(const Document &document, const RenderOptions &options) {
    return singlePixelTiff(document) ||
           (passthroughGrid(document) && !pageCropped(document.pages.front(), options));
}
Canvas passthroughCanvas(const Document &document, const Options &options) {
    Canvas canvas;
    const auto source = sourceSize(document);
    canvas.size = scaledSize(options, source);
    const auto &model = document.pages.front().model;
    canvas.minimum = model.inverse(cv::Point2d(0, 0));
    canvas.maximum =
        model.inverse(cv::Point2d(source.width - 1, source.height - 1) * document.analysis_scale);
    const auto footprint =
        model.inverse(cv::Point2d(source.width, source.height) * document.analysis_scale) -
        canvas.minimum;
    canvas.ppu = canvas.size.width / footprint.x;
    canvas.yppu = canvas.size.height / footprint.y;
    canvas.origin = model.inverse(cv::Point2d(.5 * source.width / canvas.size.width - .5,
                                              .5 * source.height / canvas.size.height - .5) *
                                  document.analysis_scale);
    canvas.height_ratio = options.height;
    canvas.output_scale = options.scale;
    canvas.conservative_ppu = 1. / document.analysis_scale;
    canvas.explicit_width = bool(options.width);
    return canvas;
}
std::shared_ptr<const CanvasGeometry> canvasGeometry(const Document &document,
                                                     PreparedRenderPage &prepared,
                                                     const PipelineCallbacks &callbacks) {
    return cachedMeasurement(
        prepared, prepared.canvas_geometry,
        [&] {
            return measureCanvasGeometry(*prepared.projection, sourceSize(document),
                                         document.analysis_scale, callbacks);
        },
        callbacks);
}
Canvas uncroppedCanvas(const Document &document, std::size_t page, const Options &options,
                       const PipelineCallbacks &callbacks) {
    if (passthroughGrid(document))
        return passthroughCanvas(document, options);
    const auto prepared = preparedPage(*document.render_cache, document, page, callbacks);
    return canvasForGeometry(*canvasGeometry(document, *prepared, callbacks), options);
}
bool boundedCanvas(const Document &document, PreparedRenderPage &prepared,
                   const PipelineCallbacks &callbacks) {
    return !passthroughGrid(document) && canvasGeometry(document, prepared, callbacks)->bounded;
}
cv::Rect2d canvasFootprint(const Canvas &canvas) {
    return {canvas.origin.x - .5 / canvas.ppu, canvas.origin.y - .5 / canvas.yppu,
            canvas.size.width / canvas.ppu, canvas.size.height / canvas.yppu};
}
Canvas croppedWithin(Canvas crop, const Canvas &uncropped) {
    if (!crop.crop.is_null() && crop.crop.value("blank", false))
        return crop;
    const auto bounds = canvasFootprint(uncropped);
    constexpr double tolerance = 1e-6;
    const double left = std::max(0., std::ceil((bounds.x - crop.origin.x) * crop.ppu - tolerance)),
                 top = std::max(0., std::ceil((bounds.y - crop.origin.y) * crop.yppu - tolerance)),
                 right =
                     std::min(crop.size.width - 1.,
                              std::floor((bounds.br().x - crop.origin.x) * crop.ppu + tolerance)),
                 bottom =
                     std::min(crop.size.height - 1.,
                              std::floor((bounds.br().y - crop.origin.y) * crop.yppu + tolerance));
    if (left <= 0. && top <= 0. && right >= crop.size.width - 1. && bottom >= crop.size.height - 1.)
        return crop;
    if (!(right >= left && bottom >= top))
        throw PaperAreaNotFound("cannot auto-crop: the page lies beyond its bounded canvas");
    crop.origin += cv::Point2d(left / crop.ppu, top / crop.yppu);
    crop.size = {int(right - left) + 1, int(bottom - top) + 1};
    if (crop.crop_footprint)
        crop.crop_footprint = *crop.crop_footprint & bounds;
    if (!crop.crop.is_null()) {
        const auto last = crop.origin + cv::Point2d((crop.size.width - 1.) / crop.ppu,
                                                    (crop.size.height - 1.) / crop.yppu);
        crop.crop["bounds_flat"] = {point(crop.origin), point(last)};
        crop.crop["within_bounded_canvas"] = true;
    }
    return crop;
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

Canvas customCropCanvas(Canvas canvas, const std::array<double, 4> &bounds,
                        const RenderOptions &options) {
    const cv::Point2d low(bounds[0], bounds[1]), high(bounds[2], bounds[3]);
    double requested_width = 0;
    if (options.width) {
        requested_width = std::ceil(*options.width * options.scale);
        const double intervals =
            requested_width > 1 ? requested_width - 1 : (*options.width - 1) * options.scale;
        canvas.ppu = intervals / (high.x - low.x);
        canvas.yppu = canvas.ppu * options.height;
    }
    constexpr double whole_pixel_tolerance = 1e-6;
    const double width =
        options.width ? requested_width
                      : std::floor((high.x - low.x) * canvas.ppu + whole_pixel_tolerance) + 1;
    const double height = std::floor((high.y - low.y) * canvas.yppu + whole_pixel_tolerance) + 1;
    if (!std::isfinite(width) || !std::isfinite(height) || width < 1 || height < 1 ||
        width > 2147483646 || height > 2147483646)
        throw Error("custom crop dimensions exceed integer limits");
    canvas.origin = low;
    canvas.size = {int(width), int(height)};
    canvas.crop = {{"mode", "manual"},
                   {"algorithm", "custom rectangle"},
                   {"bounds_flat", json::array({point(low), point(high)})}};
    return expandedCropCanvas(canvas, options.extra_crop_margin);
}

PreparedContentCrop measurePreparedContent(const Document &document, const PageResult &fit,
                                           const PaperOutline &paper,
                                           const PageProjection &projection,
                                           const PipelineCallbacks &callbacks) {
    auto source_paper = paper;
    source_paper.observed_mask.release();
    for (auto &point : source_paper.boundary)
        point /= document.analysis_scale;
    for (auto &point : source_paper.content_boundary)
        point /= document.analysis_scale;
    source_paper.uncertainty_px /= document.analysis_scale;
    const bool blank_hint = assessedBlankForContentCrop(fit, document);
    PreparedContentCrop result;
    result.content = detectPrintedContent(sourceImage(document).bgr, source_paper, blank_hint);
    checkCancelled(callbacks);
    if (!result.content.boundary.empty()) {
        result.geometry = measureContentCrop(result.content, projection, document.analysis_scale);
        std::vector<cv::Point2d>().swap(result.content.boundary);
        std::vector<cv::Point2d>().swap(result.content.notation_boundary);
        std::vector<cv::Point2d>().swap(result.content.print_boundary);
    }
    result.content.diagnostics.erase("component_bounds");
    return result;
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
    if (single_pixel_tiff) {
        assessment["action"] = "passthrough";
        fits.push_back(unwarpedFit(gray.size()));
    } else if (assessment["action"] == "passthrough" && options.music != true &&
               options.page_count != 2)
        fits.push_back(unwarpedFit(gray.size()));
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
                options.crinkled.value_or(true))
                alignPairedFrame(documents.front(), document.analysis_bgr,
                                 [&] { checkCancelled(callbacks); });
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
    if (options.page_count == 2 && fits.size() != 2 && !single_pixel_tiff) {
        auto spread = fitSpreadRegions(document, splitAtFold(gray), options, callbacks);
        if (!spread)
            throw Error("Facing pages were not detected in the source image.");
        fits = std::move(*spread);
    }
    finish();
    return document;
}

namespace {
std::optional<cv::Vec3b> cropColour(const std::string &background) {
    if (background == "white")
        return cv::Vec3b(255, 255, 255);
    if (background.size() != 7 || background[0] != '#' ||
        !std::all_of(background.begin() + 1, background.end(),
                     [](unsigned char c) { return std::isxdigit(c); }))
        return std::nullopt;
    const auto channel = [&](int at) {
        return static_cast<std::uint8_t>(std::stoi(background.substr(at, 2), nullptr, 16));
    };
    return cv::Vec3b(channel(5), channel(3), channel(1));
}
} // namespace

bool validCrop(const std::string &crop) {
    return crop.empty() || crop == "tight" || crop == "loose" || contentCrop(crop);
}
bool validCropBackground(const std::string &background) {
    return background == "transparent" || background == "paper" || background == "photographed" ||
           cropColour(background).has_value();
}

namespace detail {
namespace {
cv::Vec3b paperColour(const cv::Mat &bgr, const cv::Mat &page) {
    std::array<std::array<std::size_t, 256>, 3> channels{};
    std::array<std::size_t, 256> lightness{};
    const auto each = [&](const auto &visit) {
        for (int y = 0; y < bgr.rows; y += 2) {
            const auto *pixel = bgr.ptr<cv::Vec3b>(y);
            const auto *inside = page.ptr<std::uint8_t>(y);
            for (int x = 0; x < bgr.cols; x += 2)
                if (inside[x] == 255)
                    visit(pixel[x]);
        }
    };
    const auto light = [](const cv::Vec3b &p) { return (p[0] * 29 + p[1] * 150 + p[2] * 77) >> 8; };
    std::size_t count = 0;
    each([&](const cv::Vec3b &p) { ++lightness[light(p)], ++count; });
    if (!count)
        return {255, 255, 255};
    int middle = 0;
    for (std::size_t below = 0; middle < 255 && (below += lightness[middle]) < count / 2;)
        ++middle;
    std::size_t lighter = 0;
    each([&](const cv::Vec3b &p) {
        if (light(p) >= middle) {
            for (int c = 0; c < 3; ++c)
                ++channels[c][p[c]];
            ++lighter;
        }
    });
    cv::Vec3b colour;
    for (int c = 0; c < 3; ++c) {
        int value = 0;
        for (std::size_t below = 0;
             value < 255 && (below += channels[c][value]) < (lighter + 1) / 2;)
            ++value;
        colour[c] = static_cast<std::uint8_t>(value);
    }
    return colour;
}
} // namespace

std::optional<CropBackdrop> cropBackdrop(const Document &document, const PageProjection &projection,
                                         const Canvas &planned, const Canvas &canvas,
                                         const RenderOptions &options, std::size_t page) {
    const bool whole = canvas.crop.is_null() || canvas.crop.value("mode", "") != "content-layer";
    const bool blank = !canvas.crop.is_null() && canvas.crop.value("blank", false);
    if (((canvas.page_mask.empty() || whole) && !canvas.crop_footprint) || blank ||
        options.crop_background == "photographed")
        return std::nullopt;
    const auto prepared = preparedPage(*document.render_cache, document, page);
    CropBackdrop backdrop;
    backdrop.whole = whole;
    backdrop.page =
        canvas.page_mask.empty()
            ? *cachedMeasurement(
                  *prepared, prepared->full_page_mask,
                  [&] { return cv::Mat(analysisSize(document), CV_8U, cv::Scalar(255)); })
            : canvas.page_mask;
    if (canvas.crop_footprint) {
        const auto &area = *canvas.crop_footprint;
        const auto edge = [](double value, int limit) {
            return static_cast<int>(std::clamp(std::ceil(value - 1e-7), 0., double(limit)));
        };
        const auto size = canvas.unrotated_size.empty() ? canvas.size : canvas.unrotated_size;
        const int left = edge((area.x - canvas.origin.x) * canvas.ppu, size.width),
                  top = edge((area.y - canvas.origin.y) * canvas.yppu, size.height),
                  right = edge((area.br().x - canvas.origin.x) * canvas.ppu, size.width),
                  bottom = edge((area.br().y - canvas.origin.y) * canvas.yppu, size.height);
        backdrop.retained =
            rotatedRect({left, top, right - left, bottom - top}, canvas.quarter_turns, size);
    }
    backdrop.report = {{"background", options.crop_background}};
    if (options.crop_background == "transparent")
        return backdrop;
    backdrop.transparent = false;
    if (options.crop_background == "paper") {
        backdrop.colour = cachedPaperColour(*prepared, backdrop.page, [&] {
            const auto analysis = analysisPixels(document);
            return analysis.size() == backdrop.page.size() ? paperColour(analysis, backdrop.page)
                                                           : cv::Vec3b(255, 255, 255);
        });
        if (options.synthesize_paper) {
            auto paper_plan = planned;
            if (paper_plan.page_mask.empty())
                paper_plan.page_mask = backdrop.page;
            backdrop.paper = PaperSynthesis::make(document, projection, paper_plan, canvas,
                                                  backdrop.colour, &backdrop.report["synthesis"],
                                                  prepared->paper_synthesis.get());
        }
    } else if (const auto colour = cropColour(options.crop_background))
        backdrop.colour = *colour;
    std::vector<std::vector<cv::Point>> outer;
    cv::findContours(backdrop.page, outer, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    cv::Mat filled = cv::Mat::zeros(backdrop.page.size(), CV_8U);
    cv::fillPoly(filled, outer, cv::Scalar(255));
    cv::Mat trimmed;
    cv::erode(filled, trimmed, cv::Mat(), {-1, -1}, 2, cv::BORDER_CONSTANT, cv::Scalar(0));
    cv::Mat painted;
    cv::bitwise_and(backdrop.page, trimmed, painted);
    backdrop.page = painted;
    backdrop.report["colour"] = {backdrop.colour[2], backdrop.colour[1], backdrop.colour[0]};
    return backdrop;
}
} // namespace detail

namespace {
cv::Mat outlinePageMask(cv::Size size, const std::vector<cv::Point2d> &outline) {
    cv::Mat mask = cv::Mat::zeros(size, CV_8U);
    constexpr int shift = 4;
    std::vector<cv::Point> points;
    for (const auto &point : outline)
        points.emplace_back(cvRound(point.x * (1 << shift)), cvRound(point.y * (1 << shift)));
    if (points.size() >= 3)
        cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{points}, 255, cv::LINE_AA, shift);
    return mask;
}
bool croppedToPage(const Canvas &canvas) {
    return !canvas.crop.is_null() && !canvas.crop.value("blank", false) &&
           !canvas.crop.value("no_op", false);
}

struct PageBound {
    cv::Point2d low, high;
    std::array<bool, 4> sides{};
};
void boundGeometry(detail::PhysicalCropGeometry &geometry, const PageBound &bound) {
    const auto clip = [&](cv::Point2d &point) {
        if (bound.sides[0])
            point.x = std::max(point.x, bound.low.x);
        if (bound.sides[1])
            point.y = std::max(point.y, bound.low.y);
        if (bound.sides[2])
            point.x = std::min(point.x, bound.high.x);
        if (bound.sides[3])
            point.y = std::min(point.y, bound.high.y);
    };
    for (auto &point : geometry.flat)
        clip(point);
    clip(geometry.low);
    clip(geometry.high);
}
std::optional<detail::ContentCropGeometry> joined(std::optional<detail::ContentCropGeometry> marks,
                                                  const detail::ContentCropGeometry *more) {
    if (!more)
        return marks;
    if (!marks)
        return *more;
    marks->protected_low = {std::min(marks->protected_low.x, more->protected_low.x),
                            std::min(marks->protected_low.y, more->protected_low.y)};
    marks->protected_high = {std::max(marks->protected_high.x, more->protected_high.x),
                             std::max(marks->protected_high.y, more->protected_high.y)};
    marks->protected_samples.insert(marks->protected_samples.end(), more->protected_samples.begin(),
                                    more->protected_samples.end());
    return marks;
}
Canvas layerCropCanvas(const Document &document, const PageResult &fit,
                       const LayerMeasurements &layers, const PaperOutline *physical,
                       const PageBound *bound, const detail::ContentCropGeometry *print_beyond,
                       Canvas canvas, const detail::PageProjection &projection,
                       const detail::Options &combined, const RenderOptions &options,
                       detail::PreparedRenderPage &prepared, const PipelineCallbacks &callbacks) {
    using namespace detail;
    if (layers.outline.size() < 3)
        throw PaperAreaNotFound("cannot auto-crop: the layer separation found no page");
    if (!physical &&
        layers.diagnostics.value("fractions", nlohmann::json::object()).value("page", 1.) <= 0.)
        throw PaperAreaNotFound("cannot auto-crop: no paper in the photograph");
    const auto measured_content = [&](bool include_handwriting) {
        return cachedMeasurement(
            prepared, prepared.layer_content[include_handwriting ? 1 : 0], [&] {
                return measureLayerContent(document, fit, layers, projection, include_handwriting,
                                           physical, bound != nullptr, callbacks, &prepared);
            });
    };
    if (contentCrop(options.crop)) {
        const auto content = measured_content(options.content_handwriting);
        canvas = contentCropCanvas(canvas, content->content, projection, document.analysis_scale,
                                   combined, content->geometry ? &*content->geometry : nullptr);
        if (!canvas.crop.is_null())
            canvas.crop["layer_page_bounded_by_paper"] = bound != nullptr;
        return canvas;
    }
    const cv::Rect bounds = cv::boundingRect(layers.outline);
    const cv::Size frame = layers.labels.size();
    const bool recovered = layers.diagnostics.contains("recovered_page_support");
    const bool tight = options.crop == "tight";
    const bool guarded = tight && !layers.tight_outline.empty();
    const bool filled =
        (physical && physical->diagnostics.value("frame_filled", false)) ||
        (!guarded && bounds.x <= 2 && bounds.y <= 2 && bounds.br().x >= frame.width - 2 &&
         bounds.br().y >= frame.height - 2 &&
         cv::countNonZero(layerPageMask(layers)) >= .99 * double(frame.width) * frame.height);
    PaperOutline paper;
    for (const auto &point : guarded && !filled ? layers.tight_outline : layers.outline)
        paper.boundary.emplace_back(point);
    paper.confidence = .8;
    paper.uncertainty_px = 2.;
    if (!tight && recovered)
        paper.uncertainty_px = std::max(
            paper.uncertainty_px,
            layers.diagnostics["recovered_page_support"].value("physical_uncertainty_pixels", 2.));
    paper.diagnostics = {{"source", "layers"},
                         {"frame_filled", filled},
                         {"layers", layers.diagnostics},
                         {"recovery_guard_applied_to_support", guarded}};
    auto &geometry_slot =
        tight && recovered ? prepared.layer_tight_geometry : prepared.layer_physical_geometry;
    const bool bounded = bound && !filled;
    const auto measured = bounded ? std::make_shared<const PhysicalCropGeometry>([&] {
        auto geometry = measurePhysicalCrop(paper, projection, callbacks);
        boundGeometry(geometry, *bound);
        return geometry;
    }())
                                  : cachedMeasurement(prepared, geometry_slot, [&] {
                                        return measurePhysicalCrop(paper, projection, callbacks);
                                    });
    const auto protected_content = tight && !filled ? measured_content(true) : nullptr;
    const auto interior =
        protected_content
            ? cachedMeasurement(
                  prepared, prepared.interior_crop,
                  [&] {
                      const auto marks = joined(protected_content->geometry, print_beyond);
                      return measureInteriorCrop(*measured, callbacks, marks ? &*marks : nullptr);
                  })
            : nullptr;
    if (protected_content)
        paper.diagnostics["protected_content"] = protected_content->content.diagnostics;
    canvas =
        cropCanvas(canvas, paper, projection, combined, measured.get(), interior.get(), callbacks);
    canvas.crop["layer_page_bounded_by_paper"] = bounded;
    return canvas;
}
} // namespace

namespace {
void grownToFold(cv::Mat &mask, const BoundingFold &bound) {
    if (!bound.fold.vertical) {
        cv::Mat turned = mask.t();
        grownToFold(turned, {detail::transposed(bound.fold), bound.page_side, {}});
        cv::transpose(turned, mask);
        return;
    }
    for (int y = 0; y < mask.rows; ++y) {
        auto *row = mask.ptr<std::uint8_t>(y);
        double at = detail::foldColumn(bound.fold, y + .5);
        if (!std::isfinite(at))
            continue;
        at = std::clamp(at, -1., double(mask.cols));
        if (bound.page_side < 0) {
            int edge = mask.cols - 1;
            while (edge >= 0 && !row[edge])
                --edge;
            const int to = static_cast<int>(std::min<double>(mask.cols - 1, std::floor(at)));
            for (int x = edge + 1; edge >= 0 && x <= to; ++x)
                row[x] = 255;
        } else {
            int edge = 0;
            while (edge < mask.cols && !row[edge])
                ++edge;
            const int from = static_cast<int>(std::max(0., std::ceil(at)));
            for (int x = from; edge < mask.cols && x < edge; ++x)
                row[x] = 255;
        }
    }
}

struct CutShort {
    std::array<double, 3> polynomial{};
    double center = 0., normalizer = 1., uncertainty = 2.;
    double x(double y) const {
        const double t = (y - center) / normalizer;
        return polynomial[0] + polynomial[1] * t + polynomial[2] * t * t;
    }
};

std::optional<CutShort> cutShortOfFold(const PaperOutline &outline, const BoundingFold &bound,
                                       const std::vector<cv::Point> &print, const cv::Mat &gray) {
    const auto bindings = outline.diagnostics.find("bindings");
    if (bindings == outline.diagnostics.end() || !bindings->is_array() || gray.empty() ||
        print.size() < 3)
        return std::nullopt;
    const double middle_row = (gray.rows - 1) / 2.;
    const double fold = detail::foldColumn(bound.fold, middle_row);
    if (!std::isfinite(fold))
        return std::nullopt;
    double print_edge = bound.page_side < 0 ? -1e9 : 1e9;
    for (const auto &point : print)
        print_edge = bound.page_side < 0 ? std::max(print_edge, double(point.x))
                                         : std::min(print_edge, double(point.x));
    for (const auto &binding : *bindings) {
        if (!binding.is_object() ||
            binding.value("side", "") != (bound.page_side < 0 ? "right" : "left"))
            continue;
        const std::string trigger = binding.value("trigger", "");
        if (trigger != "nearer persistent sheet edge" && trigger != "ambiguous shaded side")
            continue;
        const auto polynomial = binding.find("image_x_polynomial");
        CutShort cut;
        cut.center = detail::numberAt(binding, "center_y");
        cut.normalizer = detail::numberAt(binding, "y_normalizer");
        if (polynomial == binding.end() || !polynomial->is_array() || polynomial->size() != 3 ||
            !std::all_of(polynomial->begin(), polynomial->end(),
                         [](const nlohmann::json &value) { return value.is_number(); }) ||
            !std::isfinite(cut.center) || !(cut.normalizer > 0))
            continue;
        for (int k = 0; k < 3; ++k)
            cut.polynomial[k] = (*polynomial)[k].get<double>();
        const double uncertainty = detail::numberAt(binding, "uncertainty_px");
        cut.uncertainty = std::isfinite(uncertainty) ? std::clamp(uncertainty, 2., 20.) : 2.;
        const double at_middle = cut.x(middle_row);
        const double beyond = (fold - at_middle) * -bound.page_side;
        if (!std::isfinite(beyond) || beyond < .005 * gray.cols || beyond > .1 * gray.cols ||
            std::abs(at_middle - print_edge) > .0075 * gray.cols)
            continue;
        std::vector<std::uint8_t> strip, inside;
        for (int y = 0; y < gray.rows; y += 2) {
            const double at = detail::foldColumn(bound.fold, y + .5), edge = cut.x(y + .5);
            if (!std::isfinite(at) || !std::isfinite(edge))
                continue;
            const int from = cvRound(std::min(at, edge)) + 2, to = cvRound(std::max(at, edge)) - 2;
            const int width = to - from + 1;
            if (width < 2)
                continue;
            const int inside_from = bound.page_side < 0 ? from - width : to + 1;
            const auto *row = gray.ptr<std::uint8_t>(y);
            for (int x = from; x <= to; ++x)
                if (x >= 0 && x < gray.cols)
                    strip.push_back(row[x]);
            for (int x = inside_from; x < inside_from + width; ++x)
                if (x >= 0 && x < gray.cols)
                    inside.push_back(row[x]);
        }
        if (strip.size() < 64 || inside.size() < 64)
            continue;
        const auto brighter = [](std::vector<std::uint8_t> &values) {
            const auto at = values.begin() + values.size() * 7 / 10;
            std::nth_element(values.begin(), at, values.end());
            return double(*at);
        };
        const double strip_paper = brighter(strip), inside_paper = brighter(inside);
        if (strip_paper < .8 * inside_paper)
            continue;
        return cut;
    }
    return std::nullopt;
}

void grownPastCut(cv::Mat &mask, const BoundingFold &bound, const CutShort &cut) {
    const double tolerance = std::max(4., 2. * cut.uncertainty);
    for (int y = 0; y < mask.rows; ++y) {
        auto *row = mask.ptr<std::uint8_t>(y);
        double at = detail::foldColumn(bound.fold, y + .5);
        const double edge_at = cut.x(y + .5);
        if (!std::isfinite(at) || !std::isfinite(edge_at))
            continue;
        at = std::clamp(at, -1., double(mask.cols));
        if (bound.page_side < 0) {
            int edge = mask.cols - 1;
            while (edge >= 0 && !row[edge])
                --edge;
            if (edge < 0 || std::abs(edge - edge_at) > tolerance)
                continue;
            const int to = static_cast<int>(std::min<double>(mask.cols - 1, std::floor(at)));
            for (int x = edge + 1; x <= to; ++x)
                row[x] = 255;
        } else {
            int edge = 0;
            while (edge < mask.cols && !row[edge])
                ++edge;
            if (edge >= mask.cols || std::abs(edge - edge_at) > tolerance)
                continue;
            const int from = static_cast<int>(std::max(0., std::ceil(at)));
            for (int x = from; x < edge; ++x)
                row[x] = 255;
        }
    }
}

bool placedByUser(const BoundingFold &bound) { return bound.diagnostics.value("user", false); }
void keepPlacedFolds(std::vector<BoundingFold> &folds) {
    folds.erase(std::remove_if(folds.begin(), folds.end(),
                               [](const BoundingFold &bound) { return !placedByUser(bound); }),
                folds.end());
}

PaperOutline clippedAtFolds(const Document &document, std::size_t page, const cv::Mat &analysis,
                            PaperOutline outline, const PipelineCallbacks &callbacks) {
    if (outline.boundary.size() < 3 || analysis.empty())
        return outline;
    const auto &fit = document.pages.at(page);
    const bool own = fit.folds.has_value();
    const auto found = own ? std::vector<PageFold>{} : *detail::foundPageFolds(document);
    const auto print = detail::targetInkOutline(fit, found, .01 * analysis.cols);
    nlohmann::json measured;
    const auto bounding =
        boundingFolds(document, page, found, print, .005 * analysis.cols, &measured, callbacks);
    outline.diagnostics["folds"] = measured;
    if (bounding.empty())
        return outline;
    const auto placed = [own](const BoundingFold &bound) { return own || placedByUser(bound); };
    if ((outline.diagnostics.contains("paired_frame_sides") ||
         outline.diagnostics.contains("projecting_frame") ||
         outline.diagnostics.contains("platen_strip")) &&
        std::none_of(bounding.begin(), bounding.end(), placed))
        return outline;
    std::vector<std::optional<CutShort>> cuts;
    for (const auto &bound : bounding)
        cuts.push_back(placed(bound) ? std::nullopt
                                     : cutShortOfFold(outline, bound, print, grayPixels(document)));
    const auto grown =
        std::count_if(cuts.begin(), cuts.end(), [](const auto &cut) { return cut.has_value(); });
    const double inset_most = analysis.cols / 60., past_print = .0025 * analysis.cols;
    auto inset_bounding = bounding;
    for (auto &bound : inset_bounding) {
        double inset = inset_most;
        if (print.size() >= 3) {
            const auto relation = detail::measureFoldPrint(bound.fold, print, 0.);
            const double nearest = bound.page_side < 0 ? -relation.most : relation.least;
            if (relation.valid_geometry && std::isfinite(nearest))
                inset = std::clamp(nearest - past_print, 0., inset_most);
        }
        for (auto &point : bound.fold.points)
            (bound.fold.vertical ? point.x : point.y) += bound.page_side * inset;
    }
    const auto clip = [&](const std::vector<cv::Point2d> &polygon,
                          const std::vector<BoundingFold> &bounds) {
        cv::Mat mask = cv::Mat::zeros(analysis.size(), CV_8U);
        std::vector<cv::Point> points;
        for (const auto &point : polygon)
            points.emplace_back(cvRound(point.x), cvRound(point.y));
        cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{points}, 255);
        for (std::size_t i = 0; i < bounds.size(); ++i) {
            const auto &bound = bounds[i];
            if (placed(bound))
                grownToFold(mask, bound);
            else if (cuts[i])
                grownPastCut(mask, bound, *cuts[i]);
            cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{beyondFold(bound, mask.size())},
                         0);
        }
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        const auto largest =
            std::max_element(contours.begin(), contours.end(), [](const auto &a, const auto &b) {
                return cv::contourArea(a) < cv::contourArea(b);
            });
        std::vector<cv::Point2d> clipped;
        if (largest != contours.end()) {
            std::vector<cv::Point> simplified;
            cv::approxPolyDP(*largest, simplified, 1., true);
            for (const auto &point : simplified)
                clipped.emplace_back(point);
        }
        return clipped;
    };
    auto boundary = clip(outline.boundary, bounding);
    if (boundary.size() < 3) {
        if (document.options.boundary)
            throw PaperAreaNotFound("cannot auto-crop: no paper on this side of the boundary");
        return outline;
    }
    const auto printWithin = [&](const std::vector<cv::Point2d> &polygon) {
        cv::Mat inside = cv::Mat::zeros(analysis.size(), CV_8U), printed = inside.clone();
        std::vector<cv::Point> points;
        for (const auto &point : polygon)
            points.emplace_back(cvRound(point.x), cvRound(point.y));
        cv::fillPoly(inside, std::vector<std::vector<cv::Point>>{points}, 255);
        cv::fillPoly(printed, std::vector<std::vector<cv::Point>>{print}, 255);
        return cv::countNonZero(inside & printed);
    };
    if (!own && print.size() >= 3) {
        auto certain = bounding;
        keepPlacedFolds(certain);
        auto uncut = certain.empty() ? outline.boundary : clip(outline.boundary, certain);
        if (printWithin(boundary) < .75 * printWithin(uncut)) {
            outline.diagnostics["folds_within_print"] = bounding.size();
            if (certain.empty())
                return outline;
            boundary = std::move(uncut);
            keepPlacedFolds(inset_bounding);
        }
    }
    auto content =
        clip(outline.content_boundary.size() >= 3 ? outline.content_boundary : outline.boundary,
             inset_bounding);
    if (content.size() >= 3)
        outline.content_boundary = std::move(content);
    const cv::Mat found_mask = outlinePageMask(analysis.size(), outline.boundary) > 127,
                  clipped_mask = outlinePageMask(analysis.size(), boundary) > 127;
    const double found_area = cv::countNonZero(found_mask),
                 changed = cv::countNonZero(found_mask != clipped_mask);
    if (changed <= .005 * found_area && !document.options.boundary)
        return outline;
    outline.boundary = std::move(boundary);
    if (!outline.observed_mask.empty())
        outline.observed_mask =
            outline.observed_mask & outlinePageMask(analysis.size(), outline.boundary);
    outline.diagnostics["clipped_at_folds"] = bounding.size();
    if (grown > 0)
        outline.diagnostics["grown_to_folds"] = grown;
    outline.diagnostics["frame_filled"] = false;
    return outline;
}

PaperOutline detectedPaper(const Document &document, std::size_t page, const cv::Mat &analysis,
                           const PipelineCallbacks &callbacks) {
    const auto &fit = document.pages.at(page);
    if (document.pages.size() == 1 && fit.staves.empty() && !fit.evidence)
        return detectPhysicalPage(analysis);
    std::vector<PageModel> other_pages;
    for (std::size_t i = 0; i < document.pages.size(); ++i)
        if (i != page && !detail::pagesStacked(document))
            other_pages.push_back(detail::pageSeenFrom(document, page, i).model);
    auto target = fit.model;
    for (const auto &end : target.inverse(detail::mixedTextEnds(target)))
        if (detail::finite(end))
            target.music_bounds = {
                std::min(target.music_bounds[0], end.x), std::min(target.music_bounds[1], end.y),
                std::max(target.music_bounds[2], end.x), std::max(target.music_bounds[3], end.y)};
    return detectPhysicalPage(analysis, target, other_pages,
                              [&] { detail::checkCancelled(callbacks); });
}

std::optional<PaperOutline> customCropPaper(const Document &document, std::size_t page,
                                            const detail::PageProjection &projection,
                                            const PipelineCallbacks &callbacks) {
    try {
        auto paper = detectedPaper(document, page, analysisPixels(document), callbacks);
        (void)detail::measurePhysicalCrop(paper, projection, callbacks);
        if (paper.diagnostics.value("frame_filled", false))
            return std::nullopt;
        return paper;
    } catch (const PaperAreaNotFound &) {
        return std::nullopt;
    }
}
Canvas planCustomCrop(const Document &document, std::size_t page, Canvas canvas,
                      const RenderOptions &options, detail::PreparedRenderPage &prepared,
                      const PipelineCallbacks &callbacks) {
    using namespace detail;
    auto bounds = *document.pages.at(page).custom_crop;
    if (boundedCanvas(document, prepared, callbacks)) {
        const cv::Point2d first = canvas.origin,
                          last =
                              canvas.origin + cv::Point2d((canvas.size.width - 1.) / canvas.ppu,
                                                          (canvas.size.height - 1.) / canvas.yppu);
        const std::array<double, 4> within{
            std::max(bounds[0], first.x), std::max(bounds[1], first.y), std::min(bounds[2], last.x),
            std::min(bounds[3], last.y)};
        bounds = within[0] <= within[2] && within[1] <= within[3]
                     ? within
                     : std::array<double, 4>{first.x, first.y, last.x, last.y};
    }
    canvas = customCropCanvas(canvas, bounds, options);
    if (options.crop_background == "photographed" || canvas.crop.value("blank", false))
        return canvas;
    checkCancelled(callbacks);
    const auto paper = cachedMeasurement(prepared, prepared.custom_crop_paper, [&] {
        return customCropPaper(document, page, *prepared.projection, callbacks);
    });
    checkCancelled(callbacks);
    if (*paper) {
        canvas.page_mask = *cachedMeasurement(prepared, prepared.custom_page_mask, [&] {
            return outlinePageMask(analysisSize(document), (*paper)->boundary);
        });
        canvas.crop["page_mask"] = "paper outline";
    }
    return canvas;
}
Canvas planClassicCrop(const Document &document, std::size_t page, Canvas canvas,
                       const detail::Options &combined, const RenderOptions &options,
                       detail::PreparedRenderPage &prepared, const PipelineCallbacks &callbacks);
std::optional<Canvas> unrotatedPlan(const Document &document, std::size_t page,
                                    const RenderOptions &options,
                                    detail::PreparedRenderPage &prepared,
                                    const PipelineCallbacks &callbacks, bool asked);
struct LayerPageCheck {
    nlohmann::json report;
    std::optional<PageBound> bound;
    std::optional<detail::ContentCropGeometry> print_beyond;
};
cv::Rect2d pointsBox(const std::vector<cv::Point2d> &points) {
    cv::Point2d low = points.front(), high = low;
    for (const auto &point : points) {
        low = {std::min(low.x, point.x), std::min(low.y, point.y)};
        high = {std::max(high.x, point.x), std::max(high.y, point.y)};
    }
    return cv::Rect2d(low, high);
}
std::optional<detail::ContentCropGeometry> marksBeyond(const detail::ContentCropGeometry &marks,
                                                       const detail::PhysicalCropGeometry &page,
                                                       const std::array<bool, 4> &sides) {
    detail::ContentCropGeometry beyond;
    for (const auto &mark : marks.protected_samples)
        if ((sides[0] && mark.x < page.low.x) || (sides[1] && mark.y < page.low.y) ||
            (sides[2] && mark.x > page.high.x) || (sides[3] && mark.y > page.high.y))
            beyond.protected_samples.push_back(mark);
    if (beyond.protected_samples.empty())
        return std::nullopt;
    const auto box = pointsBox(beyond.protected_samples);
    beyond.protected_low = box.tl();
    beyond.protected_high = box.br();
    return beyond;
}
bool scannedPage(const Document &document, const PaperOutline *paper,
                 detail::PreparedRenderPage &prepared) {
    using namespace detail;
    if (!paper || paper->boundary.size() < 3)
        return false;
    const auto size = analysisSize(document);
    std::array<bool, 4> reached{};
    for (const auto &point : paper->boundary) {
        reached[0] = reached[0] || point.x <= 1;
        reached[1] = reached[1] || point.y <= 1;
        reached[2] = reached[2] || point.x >= size.width - 2;
        reached[3] = reached[3] || point.y >= size.height - 2;
    }
    return std::all_of(reached.begin(), reached.end(), [](bool side) { return side; }) &&
           *cachedMeasurement(prepared, prepared.bilevel_source,
                              [&] { return bilevelPixels(sourceImage(document).bgr); });
}
bool uncorrected(const PageResult &fit) {
    return fit.model.diagnostics.value("reason", "") == detail::kNoAutoCorrection;
}
std::shared_ptr<const std::vector<StaffTrace>> unfittedStaves(const Document &document,
                                                              detail::PreparedRenderPage &prepared,
                                                              const PipelineCallbacks &callbacks) {
    return cachedMeasurement(
        prepared, prepared.unfitted_staves,
        [&] {
            std::vector<StaffTrace> staves;
            try {
                for (auto &found : detectMusicPages(grayPixels(document)))
                    std::move(found.begin(), found.end(), std::back_inserter(staves));
            } catch (const NoMusicDetected &) {
            }
            return staves;
        },
        callbacks);
}
bool paperChecksLayers(const PaperOutline &physical, bool whole_scan = false) {
    return std::isfinite(physical.confidence) && physical.confidence >= .85 &&
           !physical.diagnostics.contains("target_paper_on_sheet") &&
           (whole_scan || (!physical.diagnostics.value("frame_filled", false) &&
                           physical.content_boundary.size() >= 3));
}
bool enclosingRulePair(const cv::Mat &gray, const detail::PageProjection &projection,
                       const detail::PhysicalCropGeometry &layer,
                       const std::array<double, 4> &print) {
    const cv::Rect image(0, 0, gray.cols, gray.rows);
    const cv::Point2d span = layer.high - layer.low;
    for (int side = 0; side < 4; ++side) {
        const bool vertical = side % 2 == 0;
        const auto corner = side < 2 ? layer.low : layer.high;
        const double step = side < 2 ? -print[side] : print[side];
        const cv::Point2d across = vertical ? cv::Point2d(step, 0.) : cv::Point2d(0., step);
        const cv::Point2d along = vertical ? cv::Point2d(0., span.y) : cv::Point2d(span.x, 0.);
        int supported = 0;
        for (int i = 0; i < 24; ++i) {
            const auto p = corner + along * ((side < 2 ? 1. : -1.) * (i + 4.5) / 32.);
            const auto a = projection.forward(p);
            const auto delta = projection.forward(p + across) - a;
            const double width = cv::norm(delta);
            if (!(width >= 10. && width < .12 * std::max(gray.rows, gray.cols)) ||
                !image.contains(cv::Point(a - .15 * delta)) ||
                !image.contains(cv::Point(a + 1.25 * delta)))
                continue;
            const auto sample = [&](double t) { return gray.at<uchar>(cv::Point(a + t * delta)); };
            const int paper = std::min({sample(-.15), sample(.62), sample(1.25)});
            if (paper < 90)
                continue;
            const auto rule = [&](double from, double to) {
                for (int t = cvRound(from * width); t <= cvRound(to * width); ++t)
                    if (sample(t / width) < .73 * paper)
                        return true;
                return false;
            };
            supported += rule(0., .49) && rule(.75, 1.12);
        }
        if (supported < 17)
            return false;
    }
    return true;
}
std::optional<LayerPageCheck> layerPageCheck(const Document &document, std::size_t page,
                                             const LayerMeasurements &layers,
                                             const PaperOutline *physical,
                                             detail::PreparedRenderPage &prepared,
                                             const PipelineCallbacks &callbacks) {
    using namespace detail;
    const bool whole_scan =
        uncorrected(document.pages.at(page)) && scannedPage(document, physical, prepared);
    if (!physical || layers.outline.size() < 3 || !paperChecksLayers(*physical, whole_scan))
        return std::nullopt;
    std::shared_ptr<const PreparedContentCrop> content;
    std::shared_ptr<const PhysicalCropGeometry> paper;
    try {
        content = cachedMeasurement(
            prepared, prepared.content,
            [&] {
                return measurePreparedContent(document, document.pages.at(page), *physical,
                                              *prepared.projection, callbacks);
            },
            callbacks);
        paper = cachedMeasurement(
            prepared, prepared.physical_geometry,
            [&] { return measurePhysicalCrop(*physical, *prepared.projection, callbacks); },
            callbacks);
    } catch (const PaperAreaNotFound &) {
        return std::nullopt;
    }
    if (!content->geometry)
        return std::nullopt;
    PaperOutline outline;
    for (const auto &point : layers.outline)
        outline.boundary.emplace_back(point);
    outline.confidence = .8;
    outline.uncertainty_px = 2.;
    PhysicalCropGeometry geometry;
    try {
        geometry = measurePhysicalCrop(outline, *prepared.projection, callbacks);
    } catch (const PaperAreaNotFound &) {
        return std::nullopt;
    }
    const auto &measured = *content->geometry;
    const double span =
        std::max(geometry.high.x - geometry.low.x, geometry.high.y - geometry.low.y);
    const double allowance = std::max(3 * geometry.uncertainty, .0075 * span);
    const auto beyondLayerPage = [&](const cv::Point2d &low, const cv::Point2d &high) {
        return std::array<double, 4>{geometry.low.x - low.x, geometry.low.y - low.y,
                                     high.x - geometry.high.x, high.y - geometry.high.y};
    };
    auto beyond = beyondLayerPage(measured.robust_low, measured.robust_high);
    const auto paper_beyond = beyondLayerPage(paper->low, paper->high);
    const auto print = beyondLayerPage(measured.low, measured.high);
    const auto &fit = document.pages.at(page);
    std::array<int, 2> clipped{};
    std::array<bool, 2> clipped_rows{};
    if (fit.staves.size() >= 3 && physical->confidence >= .88 &&
        *std::max_element(print.begin(), print.end()) > allowance) {
        for (const auto &staff : fit.staves) {
            if (staff.x.size() < 8 || staff.y.size() != staff.x.size())
                continue;
            const auto mid = staff.x.size() / 2;
            std::vector<cv::Point2d> anchors{{staff.x[mid], staff.y[mid][0]},
                                             {staff.x[mid], staff.y[mid][4]}};
            if (!std::isfinite(anchors[0].x) || !std::isfinite(anchors[0].y) ||
                !std::isfinite(anchors[1].y))
                continue;
            if (staff.left)
                anchors.push_back(*staff.left);
            if (staff.right)
                anchors.push_back(*staff.right);
            const auto flat = prepared.projection->inverse(anchors);
            if (flat.size() != anchors.size())
                continue;
            const double pitch = (flat[1].y - flat[0].y) * .25;
            if (!(pitch > .001 * span && pitch < .035 * span))
                continue;
            if (flat[0].y - geometry.low.y < 3. * pitch && paper_beyond[1] > 4. * pitch &&
                print[1] > 2.5 * pitch && flat[0].y > paper->low.y)
                clipped_rows[0] = true;
            if (geometry.high.y - flat[1].y < 3. * pitch && paper_beyond[3] > 4. * pitch &&
                print[3] > 2.5 * pitch && flat[1].y < paper->high.y)
                clipped_rows[1] = true;
            if (staff.left && flat[2].x - geometry.low.x < .7 * pitch &&
                paper_beyond[0] > 1.8 * pitch && print[0] > .7 * pitch)
                ++clipped[0];
            if (staff.right && geometry.high.x - flat.back().x < .7 * pitch &&
                paper_beyond[2] > 1.8 * pitch && print[2] > .7 * pitch)
                ++clipped[1];
        }
        for (std::size_t side = 0; side < 2; ++side)
            if (clipped[side] >= 3 && 2 * clipped[side] >= static_cast<int>(fit.staves.size()))
                beyond[side * 2] = std::max(beyond[side * 2], print[side * 2]);
    }
    const auto sidesBeyond = [&](const std::array<double, 4> &distances) {
        return static_cast<int>(
            std::count_if(distances.begin(), distances.end(),
                          [&](double distance) { return distance > allowance; }));
    };
    const int paper_sides_beyond = sidesBeyond(paper_beyond);
    const bool clear_print = measured.robust_samples > 0;
    const std::string spread_side =
        document.pages.at(page).model.diagnostics.value("page_side", std::string());
    const std::size_t facing = spread_side == "left" ? 2 : spread_side == "right" ? 0 : 4;
    std::array<bool, 4> short_of_print{};
    int paper_sides_unexplained = 0;
    for (std::size_t side = 0; side < paper_beyond.size(); ++side) {
        short_of_print[side] = side != facing && clear_print && beyond[side] > allowance;
        paper_sides_unexplained += paper_beyond[side] > allowance && !short_of_print[side];
    }
    const bool scan_paper = paper_sides_beyond > 2 && scannedPage(document, physical, prepared);
    const bool corroborated = paper_sides_unexplained <= 2 || scan_paper;
    const int content_sides_beyond = sidesBeyond(beyond);
    bool cut_frame = false;
    if (document.pages.size() == 1 && !fit.folds && fit.evidence &&
        fit.evidence->reference_boundary == "printed border" &&
        fit.evidence->page_edges.size() >= 3 && physical->confidence >= .88) {
        const double radius =
            .003 * std::min(analysisSize(document).width, analysisSize(document).height);
        std::vector<cv::Point2f> poly;
        for (const auto &p : physical->boundary)
            poly.emplace_back(p);
        for (const auto &[side, row] : fit.evidence->page_edges) {
            int cut = 0;
            for (const auto &p : row)
                if (cv::pointPolygonTest(layers.outline, p, true) < radius &&
                    cv::pointPolygonTest(poly, p, true) > 3 * radius)
                    ++cut;
            if (cut >= 8 && cut > .24 * row.size())
                cut_frame = true;
        }
    }
    if (!cut_frame && clear_print && document.pages.size() == 1 && fit.staves.empty() &&
        !fit.folds && !prepared.projection->hasEdits() && !prepared.projection->keystone() &&
        paper_sides_beyond == 4 && physical->confidence >= .88 && !scan_paper) {
        const auto [least, most] = std::minmax({print[0], print[1], print[2], print[3]});
        const auto [inner, outer] =
            std::minmax({paper_beyond[0], paper_beyond[1], paper_beyond[2], paper_beyond[3]});
        if (least > allowance && most < 1.6 * least && inner > 1.5 * most &&
            outer < std::min(.2 * span, 5. * least))
            cut_frame =
                enclosingRulePair(grayPixels(document), *prepared.projection, geometry, print);
    }
    const bool cut_music = corroborated && (clipped_rows[0] || clipped_rows[1]);
    const bool suspect = cut_frame || cut_music ||
                         (corroborated && clear_print &&
                          content_sides_beyond >= (scan_paper && !whole_scan ? 2 : 1));
    PageBound bound{paper->low, paper->high, {}};
    for (std::size_t side = 0; side < bound.sides.size(); ++side)
        bound.sides[side] = paper_beyond[side] < -allowance;
    const int layer_sides_beyond =
        static_cast<int>(std::count(bound.sides.begin(), bound.sides.end(), true));
    const bool bounded = !suspect && paper_sides_beyond <= 2 && layer_sides_beyond >= 1;
    LayerPageCheck check;
    check.report = nlohmann::json{
        {"allowance_flat", allowance},
        {"clipped_staff_ends", clipped},
        {"clipped_outer_staves", clipped_rows},
        {"clipped_printed_frame", cut_frame},
        {"content_beyond_layer_page_flat", beyond},
        {"robust_content_bounds_flat", {point(measured.robust_low), point(measured.robust_high)}},
        {"robust_content_samples", measured.robust_samples},
        {"clear_print", clear_print},
        {"content_bounds_flat", {point(measured.low), point(measured.high)}},
        {"layer_outline_bounds_flat", {point(geometry.low), point(geometry.high)}},
        {"paper_outline_bounds_flat", {point(paper->low), point(paper->high)}},
        {"paper_beyond_layer_page_flat", paper_beyond},
        {"print_beyond_layer_page_sides", short_of_print},
        {"paper_sides_beyond_layer_page", paper_sides_beyond},
        {"paper_corroborates_layer_page", corroborated},
        {"bilevel_scan_paper", scan_paper},
        {"uncorrected_scan", whole_scan},
        {"content_sides_beyond_layer_page", content_sides_beyond},
        {"layer_page_sides_beyond_paper", layer_sides_beyond},
        {"layer_page_beyond_paper_sides", bound.sides},
        {"layer_page_bounded_by_paper", bounded},
        {"physical_confidence", physical->confidence},
        {"layer_page_suspect", suspect}};
    if (bounded)
        check.bound = bound;
    if (suspect && !cut_frame && !cut_music && paper_sides_beyond > 2 && !scan_paper)
        check.print_beyond = marksBeyond(measured, geometry, short_of_print);
    return check;
}
double outlineArea(const std::vector<cv::Point2d> &outline) {
    std::vector<cv::Point2f> points;
    for (const auto &point : outline)
        points.emplace_back(static_cast<float>(point.x), static_cast<float>(point.y));
    return points.size() >= 3 ? cv::contourArea(points) : 0.;
}
const char *paperInstead(const PaperOutline *physical, const LayerMeasurements &layers,
                         const std::optional<LayerPageCheck> &check, const RenderOptions &options) {
    if (physical && physical->diagnostics.contains("light_print_scan"))
        return "light print on a black scan";
    if (physical && layers.outline.size() < 3)
        return "the layers found no page";
    if (physical && physical->diagnostics.contains("platen_strip"))
        return "the candidate covers a narrow strip of the paper";
    if (physical && physical->diagnostics.contains("projecting_frame"))
        return "the printed rules project beyond the corners";
    if (physical && physical->diagnostics.contains("paired_frame_sides"))
        return "a double border surrounds the page";
    if (physical &&
        (physical->diagnostics.contains("textured_platen") ||
         physical->diagnostics.contains("confirmed_on_platen")) &&
        cv::contourArea(layers.outline) > 1.12 * outlineArea(physical->boundary))
        return "the layers include the scan bed";
    if (physical && !contentCrop(options.crop) &&
        physical->diagnostics.contains("target_paper_on_sheet"))
        return "a slip on a sheet";
    if (physical && physical->boundary.size() >= 3 &&
        !physical->diagnostics.contains("target_paper_on_sheet") &&
        cv::contourArea(layers.outline) < .3 * outlineArea(physical->boundary))
        return "the layers' page is far smaller than the paper";
    if (check && check->report.value("layer_page_suspect", false) &&
        !(options.crop == "tight" && check->print_beyond))
        return "the layers' page is suspect";
    return nullptr;
}
Canvas engineLayerCrop(const Document &document, std::size_t page, Canvas canvas,
                       const detail::Options &combined, const RenderOptions &options,
                       detail::PreparedRenderPage &prepared,
                       const std::shared_ptr<const PaperOutline> &physical,
                       const std::shared_ptr<const LayerMeasurements> &layers,
                       const std::optional<LayerPageCheck> &check,
                       const PipelineCallbacks &callbacks) {
    using namespace detail;
    if (const char *reason = paperInstead(physical.get(), *layers, check, options)) {
        canvas = planClassicCrop(document, page, canvas, combined, options, prepared, callbacks);
        if (!canvas.crop.is_null()) {
            canvas.crop["layer_page_rejected"] = reason;
            if (check)
                canvas.crop["layer_page_check"] = check->report;
        }
        return canvas;
    }
    canvas = layerCropCanvas(document, document.pages.at(page), *layers, physical.get(),
                             check && check->bound ? &*check->bound : nullptr,
                             check && check->print_beyond ? &*check->print_beyond : nullptr, canvas,
                             *prepared.projection, combined, options, prepared, callbacks);
    if (!canvas.crop.is_null() && check)
        canvas.crop["layer_page_check"] = check->report;
    if (croppedToPage(canvas) || canvas.crop.value("no_op", false)) {
        canvas.page_mask = *cachedMeasurement(prepared, prepared.layer_page_mask,
                                              [&] { return layerPageMask(*layers); });
        canvas.crop["page_mask"] = "layers";
        if ((contentCrop(options.crop) ||
             canvas.crop.value("layer_page_bounded_by_paper", false)) &&
            physical && physical->boundary.size() >= 3) {
            canvas.page_mask =
                *cachedMeasurement(prepared, prepared.layer_page_mask_within_paper, [&] {
                    cv::Mat within;
                    cv::bitwise_and(canvas.page_mask,
                                    outlinePageMask(analysisSize(document), physical->boundary),
                                    within);
                    return within;
                });
            canvas.crop["page_mask"] = "layers within the paper outline";
        }
    }
    return canvas;
}
std::vector<cv::Point2d> flatPoints(const detail::PageProjection &projection,
                                    const std::vector<cv::Point2d> &points) {
    std::vector<cv::Point2d> flat;
    for (const auto &point : projection.inverse(points))
        if (detail::finite(point))
            flat.push_back(point);
    return flat;
}
std::vector<cv::Point2d> flatPoints(const detail::PageProjection &projection,
                                    const std::vector<cv::Point> &points) {
    return flatPoints(projection, std::vector<cv::Point2d>(points.begin(), points.end()));
}
detail::PreparedEvidence measurePageEvidence(const Document &document, std::size_t page,
                                             const PaperOutline *physical,
                                             const LayerMeasurements &layers,
                                             detail::PreparedRenderPage &prepared,
                                             const PipelineCallbacks &callbacks, bool content) {
    using namespace detail;
    const auto start = std::chrono::steady_clock::now();
    const auto &projection = *prepared.projection;
    std::vector<cv::Point2d> engines;
    if (physical)
        engines = flatPoints(projection, physical->boundary);
    const auto layer_page = flatPoints(projection, layers.outline);
    engines.insert(engines.end(), layer_page.begin(), layer_page.end());
    PreparedEvidence result;
    if (engines.size() < 3)
        return result;
    const auto geometry = canvasGeometry(document, prepared, callbacks);
    result.view = renderEvidenceView(document, projection, *geometry,
                                     cv::Rect2d(geometry->low, geometry->high), pointsBox(engines),
                                     callbacks);
    std::vector<std::unique_ptr<EvidenceSource>> sources;
    if (pageModelsAvailable())
        sources = pageEvidenceSources(readsSurface(CropCheckRules{}));
    const std::size_t page_sources = sources.size();
    if (content && contentModelsAvailable())
        for (auto &source : contentEvidenceSources())
            sources.push_back(std::move(source));
    auto gathered = gatherEvidence(sources, result.view, callbacks);
    if (sources.size() > page_sources) {
        PreparedEvidence content_evidence;
        content_evidence.evidence.assign(
            std::make_move_iterator(gathered.begin() + static_cast<std::ptrdiff_t>(page_sources)),
            std::make_move_iterator(gathered.end()));
        gathered.resize(page_sources);
        (void)cachedMeasurement(
            prepared, prepared.content_evidence, [&] { return std::move(content_evidence); },
            callbacks);
    }
    result.evidence = std::move(gathered);
    auto folds = pageFolds(document, page, callbacks);
    if (physical && physical->diagnostics.contains("folds_within_print"))
        keepPlacedFolds(folds);
    if (!folds.empty()) {
        cv::Mat beyond = cv::Mat::zeros(analysisSize(document), CV_8U);
        for (const auto &bound : folds)
            cv::fillPoly(
                beyond, std::vector<std::vector<cv::Point>>{beyondFold(bound, beyond.size())}, 255);
        result.beyond_folds = maskOnGrid(beyond, projection, result.view.grid);
    }
    result.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
}
std::shared_ptr<const detail::PreparedEvidence>
pageEvidence(const Document &document, std::size_t page, const PaperOutline *physical,
             const LayerMeasurements &layers, detail::PreparedRenderPage &prepared,
             const PipelineCallbacks &callbacks, bool content = false) {
    return detail::cachedMeasurement(
        prepared, prepared.page_evidence,
        [&] {
            return measurePageEvidence(document, page, physical, layers, prepared, callbacks,
                                       content);
        },
        callbacks);
}
std::shared_ptr<const detail::PreparedEvidence>
contentEvidence(const detail::PreparedEvidence &page_evidence, detail::PreparedRenderPage &prepared,
                const PipelineCallbacks &callbacks) {
    using namespace detail;
    return cachedMeasurement(
        prepared, prepared.content_evidence,
        [&] {
            const auto start = std::chrono::steady_clock::now();
            PreparedEvidence result;
            if (contentModelsAvailable())
                result.evidence = gatherEvidence(contentEvidenceSources(), page_evidence.view,
                                                 callbacks, page_evidence.evidence);
            result.seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            return result;
        },
        callbacks);
}
Canvas movedSide(Canvas canvas, detail::CropSide side, double to) {
    using detail::CropSide;
    const bool horizontal = side == CropSide::Top || side == CropSide::Bottom;
    const double density = horizontal ? canvas.yppu : canvas.ppu;
    const double origin = horizontal ? canvas.origin.y : canvas.origin.x;
    const int count = horizontal ? canvas.size.height : canvas.size.width;
    const double index = (to - origin) * density;
    constexpr double tolerance = 1e-6;
    if (side == CropSide::Left || side == CropSide::Top) {
        const double first =
            index > 0 ? std::ceil(index - tolerance) : std::floor(index + tolerance);
        const int kept = count - int(first);
        if (kept < 1)
            return canvas;
        if (horizontal) {
            canvas.origin.y += first / density;
            canvas.size.height = kept;
        } else {
            canvas.origin.x += first / density;
            canvas.size.width = kept;
        }
    } else {
        const double last =
            index < count - 1 ? std::floor(index + tolerance) : std::ceil(index - tolerance);
        const int kept = int(last) + 1;
        if (kept < 1)
            return canvas;
        if (horizontal)
            canvas.size.height = kept;
        else
            canvas.size.width = kept;
    }
    return canvas;
}
Canvas glyphExactSides(const Document &document, const detail::PageProjection &projection,
                       const detail::CanvasGeometry &geometry, Canvas canvas,
                       const std::array<bool, 4> &trimmed, const std::array<bool, 4> &capped,
                       const std::optional<cv::Rect2d> &accepted,
                       const std::optional<cv::Rect2d> &page, nlohmann::json &moved,
                       bool tight = false) {
    using namespace detail;
    const double native = canvasForGeometry(geometry, Options{}).ppu;
    const cv::Mat source = sourceImage(document).bgr;
    if (!(native > 0.) || source.empty() || canvas.size.width < 1 || canvas.size.height < 1)
        return canvas;
    const cv::Point2d low(canvas.origin.x - .5 / canvas.ppu, canvas.origin.y - .5 / canvas.yppu);
    const cv::Point2d high(canvas.origin.x + (canvas.size.width - .5) / canvas.ppu,
                           canvas.origin.y + (canvas.size.height - .5) / canvas.yppu);
    const double page_band = (tight ? .021 : .01) * std::max(high.x - low.x, high.y - low.y);
    const double grid_band = 3. / (native * std::max(document.analysis_scale, 1e-3));
    std::optional<cv::Rect2d> within = accepted ? accepted : page;
    if (accepted && page)
        within = *accepted & *page;
    const auto index = [](CropSide side) { return static_cast<std::size_t>(side); };
    std::array<int, 4> added{};
    for (const auto side : kCropSides) {
        if (capped[index(side)] || (tight && !trimmed[index(side)]))
            continue;
        const double band = trimmed[index(side)] ? page_band : std::min(page_band, grid_band);
        const int across = std::max(2, int(std::ceil(band * native)));
        const bool horizontal = horizontalSide(side);
        const bool low_side = lowSide(side);
        const double at = horizontal ? (low_side ? low.y : high.y) : (low_side ? low.x : high.x);
        Canvas strip;
        strip.ppu = strip.yppu = native;
        const int along =
            std::max(1, int(std::ceil((horizontal ? high.x - low.x : high.y - low.y) * native)));
        const double start = at - across / native;
        const cv::Point2d edge = horizontal ? cv::Point2d(low.x, start) : cv::Point2d(start, low.y);
        strip.origin = edge + cv::Point2d(.5 / native, .5 / native);
        strip.size = horizontal ? cv::Size(along, 2 * across) : cv::Size(2 * across, along);
        cv::Mat gray;
        cv::cvtColor(
            renderRows(source, projection, document.analysis_scale, strip, 0, strip.size.height),
            gray, cv::COLOR_BGR2GRAY);
        const int diameter = std::max(5, across) | 1;
        cv::Mat closed, contrast;
        cv::morphologyEx(gray, closed, cv::MORPH_CLOSE,
                         cv::getStructuringElement(cv::MORPH_RECT, {diameter, diameter}));
        cv::subtract(closed, gray, contrast);
        const cv::Mat ink = contrast > (tight ? 68 : 32);
        cv::Mat labels, stats, centres;
        const int count = cv::connectedComponentsWithStats(ink, labels, stats, centres, 8);
        if (count <= 1)
            continue;
        std::vector<double> sums(static_cast<std::size_t>(count), 0.);
        for (int y = 0; y < labels.rows; ++y) {
            const auto *row = labels.ptr<int>(y);
            const auto *c = contrast.ptr<std::uint8_t>(y);
            for (int x = 0; x < labels.cols; ++x)
                sums[static_cast<std::size_t>(row[x])] += c[x];
        }
        const double speck = std::max(6., std::pow(.003 * along, 2.));
        const auto first = [&](int i) {
            return stats.at<int>(i, horizontal ? cv::CC_STAT_TOP : cv::CC_STAT_LEFT);
        };
        const auto extent = [&](int i) {
            return stats.at<int>(i, horizontal ? cv::CC_STAT_HEIGHT : cv::CC_STAT_WIDTH);
        };
        const auto darkness = [&](int i) {
            return sums[static_cast<std::size_t>(i)] /
                   std::max(1, stats.at<int>(i, cv::CC_STAT_AREA));
        };
        std::vector<double> print;
        for (int i = 1; i < count; ++i) {
            const bool inside = low_side ? first(i) >= across : first(i) + extent(i) <= across;
            if (inside && stats.at<int>(i, cv::CC_STAT_AREA) >= speck)
                print.push_back(darkness(i));
        }
        double print_dark = 0.;
        if (!print.empty()) {
            std::nth_element(print.begin(), print.begin() + std::ptrdiff_t(print.size() / 2),
                             print.end());
            print_dark = print[print.size() / 2];
        }
        std::vector<int> along_low(static_cast<std::size_t>(count),
                                   std::numeric_limits<int>::max()),
            along_high(static_cast<std::size_t>(count), -1);
        for (int t = low_side ? 0 : across; t < (low_side ? across : 2 * across); ++t)
            for (int a = 0; a < along; ++a) {
                const int label = horizontal ? labels.at<int>(t, a) : labels.at<int>(a, t);
                if (label <= 0)
                    continue;
                auto &lo = along_low[static_cast<std::size_t>(label)];
                auto &hi = along_high[static_cast<std::size_t>(label)];
                lo = std::min(lo, a);
                hi = std::max(hi, a);
            }
        int outermost = across;
        for (int i = 1; i < count; ++i) {
            const int from = first(i), to = from + extent(i);
            const bool cut = from < across && to > across;
            const bool beyond_band = low_side ? from == 0 : to >= 2 * across;
            const bool into_crop = low_side ? to >= 2 * across : from == 0;
            const auto label = static_cast<std::size_t>(i);
            const bool line_along =
                along_high[label] >= 0 && along_high[label] - along_low[label] + 1 > along / 3;
            if (!cut || beyond_band || stats.at<int>(i, cv::CC_STAT_AREA) < speck ||
                (line_along && !into_crop) || (print_dark > 0. && darkness(i) < .55 * print_dark))
                continue;
            if (tight) {
                const int span =
                    stats.at<int>(i, horizontal ? cv::CC_STAT_WIDTH : cv::CC_STAT_HEIGHT);
                const double coverage =
                    stats.at<int>(i, cv::CC_STAT_AREA) / static_cast<double>(extent(i) * span);
                const int inside = low_side ? to - across : across - from;
                if (into_crop || darkness(i) < 95 || span < .0025 * along || span > .032 * along ||
                    extent(i) < .004 * along || extent(i) > .033 * along ||
                    inside < .13 * extent(i) || span < .23 * extent(i) || span > 2.5 * extent(i) ||
                    coverage < .12 || coverage > .76)
                    continue;
                const int position =
                    stats.at<int>(i, horizontal ? cv::CC_STAT_LEFT : cv::CC_STAT_TOP);
                if (std::min(position, along - position - span) < .012 * along)
                    continue;
                const cv::Rect glyph(
                    stats.at<int>(i, cv::CC_STAT_LEFT), stats.at<int>(i, cv::CC_STAT_TOP),
                    stats.at<int>(i, cv::CC_STAT_WIDTH), stats.at<int>(i, cv::CC_STAT_HEIGHT));
                const int pad = std::max(3, cvRound(.002 * along));
                const cv::Rect surround = glyph + cv::Size(2 * pad, 2 * pad) - cv::Point(pad, pad);
                if (surround != (surround & cv::Rect({}, gray.size())))
                    continue;
                cv::Mat frame(surround.size(), CV_8U, cv::Scalar(1));
                frame(glyph - surround.tl()).setTo(0);
                cv::Scalar paper, variation;
                cv::meanStdDev(gray(surround), paper, variation, frame);
                if (paper[0] < 102. || variation[0] > .24 * paper[0] ||
                    cv::mean(gray(glyph), labels(glyph) == i)[0] > .47 * paper[0])
                    continue;
            }
            if (within) {
                const cv::Rect2d mark(edge + cv::Point2d(stats.at<int>(i, cv::CC_STAT_LEFT),
                                                         stats.at<int>(i, cv::CC_STAT_TOP)) *
                                                 (1. / native),
                                      cv::Size2d(stats.at<int>(i, cv::CC_STAT_WIDTH) / native,
                                                 stats.at<int>(i, cv::CC_STAT_HEIGHT) / native));
                if ((mark & *within).area() <= 0.)
                    continue;
            }
            outermost = low_side ? std::min(outermost, from) : std::max(outermost, to);
        }
        const double density = horizontal ? canvas.yppu : canvas.ppu;
        double reach = std::abs(outermost - across) / native;
        if (tight && reach > 0.)
            reach += .002 * along / native;
        if (page) {
            const double bound = horizontal
                                     ? (low_side ? page->y - grid_band : page->br().y + grid_band)
                                     : (low_side ? page->x - grid_band : page->br().x + grid_band);
            reach = std::min(reach, std::max(0., (at - bound) * (low_side ? 1. : -1.)));
        }
        added[index(side)] = reach > 0. ? int(std::ceil(reach * density - 1e-6)) : 0;
    }
    if (std::all_of(added.begin(), added.end(), [](int pixels) { return pixels == 0; }))
        return canvas;
    canvas.origin -= cv::Point2d(added[index(CropSide::Left)] / canvas.ppu,
                                 added[index(CropSide::Top)] / canvas.yppu);
    canvas.size.width += added[index(CropSide::Left)] + added[index(CropSide::Right)];
    canvas.size.height += added[index(CropSide::Top)] + added[index(CropSide::Bottom)];
    for (const auto side : kCropSides)
        if (added[index(side)])
            moved[sideName(side)] = added[index(side)];
    return canvas;
}
bool checkedCrop(const Canvas &canvas) {
    return !canvas.crop.is_null() && !canvas.crop.value("blank", false) &&
           canvas.crop.contains("bounds_flat");
}
cv::Rect2d cropRectangle(const Canvas &canvas) {
    const auto &bounds = canvas.crop.at("bounds_flat");
    return cv::Rect2d(cv::Point2d(bounds[0][0].get<double>(), bounds[0][1].get<double>()),
                      cv::Point2d(bounds[1][0].get<double>(), bounds[1][1].get<double>()));
}
std::vector<cv::Point2d> contentPage(const Document &document,
                                     const detail::PageProjection &projection,
                                     const LayerMeasurements &layers, const PaperOutline *physical,
                                     detail::PreparedRenderPage &prepared,
                                     bool layer_page_rejected) {
    std::vector<cv::Point2d> page;
    if (!layer_page_rejected ||
        (document.pages.size() != 2 && !scannedPage(document, physical, prepared)))
        page = flatPoints(projection, layers.outline);
    if (page.size() < 3 && physical)
        page = flatPoints(projection, physical->boundary);
    return page;
}
detail::EvidenceView contentMarksView(const Document &document,
                                      detail::PreparedRenderPage &prepared,
                                      const cv::Rect2d &page_box, const cv::Rect2d &box,
                                      const PipelineCallbacks &callbacks) {
    using namespace detail;
    EvidenceView fine;
    const double fine_scale = std::clamp(document.analysis_scale, kViewScale, 1.);
    if (fine_scale > 1.2 * kViewScale) {
        const auto &projection = *prepared.projection;
        const auto geometry = canvasGeometry(document, prepared, callbacks);
        cv::Rect2d region = page_box | box;
        const double margin = .04 * std::max(region.width, region.height);
        region = cv::Rect2d(region.x - margin, region.y - margin, region.width + 2. * margin,
                            region.height + 2. * margin) &
                 cv::Rect2d(geometry->low, geometry->high);
        if (region.area() > 0.)
            fine = renderEvidenceView(document, projection, *geometry, region, page_box, callbacks,
                                      fine_scale);
    }
    return fine;
}
Canvas sampledPaper(const Document &document, const detail::PageProjection &projection,
                    const detail::CanvasGeometry &geometry, Canvas canvas, nlohmann::json &report) {
    using namespace detail;
    if (document.pages.size() != 1 || !document.pages.front().staves.empty() ||
        document.pages.front().folds || projection.hasEdits() || document.options.boundary ||
        !canvas.crop.value("content_conflict", false) ||
        !canvas.crop.contains("layer_page_check") ||
        !canvas.crop.contains("protected_content_bounds_flat"))
        return canvas;
    const auto &check = canvas.crop.at("layer_page_check");
    if (!check.value("clear_print", false) ||
        !check.value("paper_corroborates_layer_page", false) ||
        !check.contains("content_bounds_flat") || check.at("content_bounds_flat").size() != 2)
        return canvas;
    const auto content = check.at("content_bounds_flat");
    const auto size = analysisSize(document);
    const double native = canvasForGeometry(geometry, Options{}).ppu * document.analysis_scale;
    const double length = (canvas.size.width - 1.) / canvas.ppu;
    if (!(native * length >= 900. && native * length < 16000.))
        return canvas;
    for (const auto side : {CropSide::Top, CropSide::Bottom}) {
        const bool top = side == CropSide::Top;
        const int end = top ? 0 : 1, sign = top ? 1 : -1;
        const double edge = canvas.origin.y + (top ? 0. : (canvas.size.height - 1.) / canvas.yppu);
        const double mark = content[end][1].get<double>();
        const double gap = sign * (mark - edge);
        if (gap < length * .01)
            continue;
        double inset = 0.;
        for (int j = 0; j <= 64; ++j) {
            const auto p =
                projection.forward(cv::Point2d(canvas.origin.x + length * j / 64., edge));
            const double limit = top ? 0. : size.height - 1.;
            if (sign * (p.y - limit) >= 0.)
                continue;
            const auto q = projection.inverse(cv::Point2d(p.x, limit));
            inset = std::max(inset, sign * (q.y - edge));
        }
        if (!(inset * native >= 4. && inset < .03 * length && inset + 8. / native < gap))
            continue;
        const int expected = cvRound(inset * native);
        Canvas strip;
        strip.origin = {canvas.origin.x, top ? edge : edge - (expected + 15.) / native};
        strip.size = {cvRound(length * native) + 1, expected + 16};
        strip.ppu = (strip.size.width - 1.) / length;
        strip.yppu = native;
        auto band =
            renderRows(analysisPixels(document), projection, 1., strip, 0, strip.size.height);
        if (!top)
            cv::flip(band, band, 0);
        const int trim = blankFrameInset(band, expected);
        if (!trim)
            continue;
        const int pixels = cvCeil(trim * canvas.yppu / native);
        if (pixels / canvas.yppu + 2. / native >= gap)
            continue;
        const double to = edge + sign * pixels / canvas.yppu;
        canvas = movedSide(std::move(canvas), side, to);
        report["unsampled_pixels"][sideName(side)] = pixels;
        auto &bounds = canvas.crop.at("protected_content_bounds_flat");
        if (sign * (to - bounds[end][1].get<double>()) > 0.) {
            if (!report.contains("engines_protected_content_bounds_flat"))
                report["engines_protected_content_bounds_flat"] = bounds;
            bounds[end][1] = to;
        }
    }
    return canvas;
}

Canvas pairedMusicEdges(const Document &document, std::size_t page,
                        const detail::PageProjection &projection,
                        const detail::CanvasGeometry &geometry, Canvas canvas,
                        nlohmann::json &report) {
    using namespace detail;
    const auto &fit = document.pages.at(page);
    if (document.pages.size() != 2 || fit.staves.size() < 4 || fit.folds || projection.hasEdits() ||
        !canvas.crop.contains("protected_content_bounds_flat") ||
        !canvas.crop.contains("layer_page_check") || canvas.crop.contains("layer_page_rejected"))
        return canvas;
    const auto &check = canvas.crop.at("layer_page_check");
    if (!check.value("clear_print", false) || check.value("physical_confidence", 0.) < .75)
        return canvas;
    const auto &marks = canvas.crop.at("protected_content_bounds_flat");
    const bool bounded = check.value("layer_page_bounded_by_paper", false);
    const auto &support =
        check.at(bounded ? "layer_outline_bounds_flat" : "paper_outline_bounds_flat");
    if (!bounded && !canvas.crop.value("content_conflict", false))
        return canvas;
    const double native = canvasForGeometry(geometry, Options{}).ppu * document.analysis_scale;
    const auto first = canvas.origin;
    const auto last = first + cv::Point2d((canvas.size.width - 1.) / canvas.ppu,
                                          (canvas.size.height - 1.) / canvas.yppu);
    const double unit = native * std::min(last.x - first.x, last.y - first.y);
    if (!(unit >= 900. && unit < 20000.))
        return canvas;
    const int edge = cvRound(.039 * unit);
    for (const auto side : kCropSides) {
        const bool horizontal = horizontalSide(side), low = lowSide(side);
        if (bounded && (horizontal || low != (page == 0)))
            continue;
        const int end = low ? 0 : 1, axis = horizontal ? 1 : 0;
        const double at = horizontal ? (low ? first.y : last.y) : (low ? first.x : last.x);
        const double mark = marks[end][axis].get<double>();
        const double extent = (support[end][axis].get<double>() - at) * (low ? -native : native);
        if (std::abs(mark - at) * native > .006 * unit || extent < .86 * edge)
            continue;
        const double length = horizontal ? last.x - first.x : last.y - first.y;
        if (!(length * native < 20000.))
            continue;
        const int along = cvRound(length * native) + 1;
        const double start = at - (low ? edge : edge - 1) / native;
        Canvas strip;
        strip.origin = horizontal ? cv::Point2d(first.x, start) : cv::Point2d(start, first.y);
        strip.size = horizontal ? cv::Size(along, 2 * edge) : cv::Size(2 * edge, along);
        strip.ppu = strip.yppu = native;
        cv::Mat gray;
        cv::cvtColor(
            renderRows(analysisPixels(document), projection, 1., strip, 0, strip.size.height), gray,
            cv::COLOR_BGR2GRAY);
        if (horizontal)
            cv::transpose(gray, gray);
        if (!low)
            cv::flip(gray, gray, 1);
        const int add = clippedMusicEdge(gray, !bounded);
        if (add <= 0 || add >= extent)
            continue;
        const double density = horizontal ? canvas.yppu : canvas.ppu;
        const int pixels = cvCeil(add * density / native - 1e-6);
        const double to = at + (low ? -pixels : pixels) / density;
        canvas = movedSide(std::move(canvas), side, to);
        report["paired_print_pixels"][sideName(side)] = pixels;
    }
    return canvas;
}
Canvas facingPrint(const Document &document, std::size_t page,
                   const detail::PageProjection &projection, const LayerMeasurements &layers,
                   Canvas canvas, nlohmann::json &report) {
    using namespace detail;
    if (document.pages.size() != 2 || document.pages[page].staves.size() < 4 ||
        projection.hasEdits() || document.pages[page].folds ||
        !layers.diagnostics.contains("leaf_sides"))
        return canvas;
    const bool left = page == 1;
    const auto side = left ? CropSide::Left : CropSide::Right;
    const auto &sides = layers.diagnostics.at("leaf_sides");
    const auto key = sideName(side);
    if (!sides.contains(key))
        return canvas;
    const auto &edge = sides.at(key);
    if (edge.value("beyond", "") != "facing" || edge.value("confidence", 0.) < .85 ||
        !edge.contains("line") || edge.at("line").size() < 12)
        return canvas;
    bool fold = false;
    if (layers.diagnostics.contains("folds"))
        for (const auto &v : layers.diagnostics.at("folds"))
            fold |= v.value("bounds_page", false) && v.value("support", 0.) > .75;
    if (!fold)
        return canvas;
    const double at = canvas.origin.x + (left ? 0. : (canvas.size.width - 1.) / canvas.ppu);
    const double sign = left ? -1. : 1.;
    std::vector<double> distances;
    for (const auto &p : edge.at("line")) {
        const auto flat = projection.inverse(cv::Point2d(p[0].get<double>(), p[1].get<double>()));
        const double y = (flat.y - canvas.origin.y) * canvas.yppu;
        if (std::isfinite(flat.x) && y >= 0. && y < canvas.size.height)
            distances.push_back((flat.x - at) * sign * canvas.ppu);
    }
    if (distances.size() < 12)
        return canvas;
    std::sort(distances.begin(), distances.end());
    const int span = canvas.size.width;
    const double low = distances[distances.size() / 10];
    const double high = distances[distances.size() * 9 / 10];
    if (distances.front() < 0. || low < .002 * span || high > .075 * span ||
        high - low > .018 * span)
        return canvas;
    const double guard = low < .004 * span ? .001 : .0016;
    const int add = cvFloor(std::min(low - guard * span, distances.front() - 2.));
    const double native = canvas.ppu * document.analysis_scale;
    if (add < 4 || !(native > 0.))
        return canvas;
    const int across = cvRound(add * native / canvas.ppu);
    const int along = cvRound((canvas.size.height - 1.) * native / canvas.yppu) + 1;
    if (across < 3 || across > 800 || along < 600 || along > 20000)
        return canvas;
    const int inside = std::max(across, cvRound(.04 * along));
    Canvas strip;
    strip.ppu = strip.yppu = native;
    strip.size = {across + inside + 1, along};
    strip.origin = {at - (left ? across : inside) / native, canvas.origin.y};
    cv::Mat gray;
    cv::cvtColor(renderRows(analysisPixels(document), projection, 1., strip, 0, along), gray,
                 cv::COLOR_BGR2GRAY);
    if (!left)
        cv::flip(gray, gray, 1);
    if (!cutAtGutter(gray, across))
        return canvas;
    const double to = at + sign * add / canvas.ppu;
    canvas = movedSide(std::move(canvas), side, to);
    report["facing_print_pixels"][key] = add;
    return canvas;
}
Canvas folioCrop(const Document &document, const detail::PageProjection &projection,
                 const detail::CanvasGeometry &geometry, Canvas canvas, nlohmann::json &report) {
    using namespace detail;
    if (document.pages.size() != 1 || document.pages.front().staves.size() < 4 ||
        document.pages.front().folds || projection.hasEdits() ||
        !canvas.crop.value("content_conflict", false) ||
        !canvas.crop.contains("protected_content_bounds_flat"))
        return canvas;
    const double native = canvasForGeometry(geometry, Options{}).ppu * document.analysis_scale;
    const double width = (canvas.size.width - 1.) * native / canvas.ppu;
    const double height = (canvas.size.height - 1.) * native / canvas.yppu;
    if (!(std::min(width, height) >= 900. && std::max(width, height) < 20000.))
        return canvas;
    const int edge = cvRound(.012 * std::min(width, height));
    const auto marks = canvas.crop.at("protected_content_bounds_flat");
    for (const auto side : {CropSide::Left, CropSide::Right}) {
        const bool left = side == CropSide::Left;
        const double at = canvas.origin.x + (left ? 0. : (canvas.size.width - 1.) / canvas.ppu);
        const double mark = marks[left ? 0 : 1][0].get<double>();
        if (std::abs(at - mark) * native > .75 * edge)
            continue;
        Canvas strip;
        strip.ppu = strip.yppu = native;
        const bool bracket = left && !document.options.boundary &&
                             canvas.crop.value("layer_page_check", nlohmann::json::object())
                                 .value("clear_print", false);
        const int extra = bracket ? edge : 0;
        strip.size = {5 * edge + 1 + extra, cvRound(height) + 1};
        strip.origin = {at - (left ? edge + extra : 4 * edge) / native, canvas.origin.y};
        auto band =
            renderRows(analysisPixels(document), projection, 1., strip, 0, strip.size.height);
        if (!left)
            cv::flip(band, band, 1);
        const int folio = clippedFolio(band.colRange(extra, band.cols), edge);
        const int add = bracket ? clippedBracket(band, edge) : 0;
        const int pixels = cvCeil(std::max(folio, add) * canvas.ppu / native - 1e-6);
        if (pixels > 0) {
            const double to = at + (left ? -pixels : pixels) / canvas.ppu;
            canvas = movedSide(std::move(canvas), side, to);
            report[add > folio ? "bracket_pixels" : "folio_pixels"][sideName(side)] = pixels;
        }
    }
    return canvas;
}
Canvas repairedGutter(const Document &document, const detail::PageProjection &projection,
                      const LayerMeasurements &layers, Canvas canvas, nlohmann::json &report) {
    using namespace detail;
    if (document.pages.size() != 1 || document.pages.front().staves.size() < 6 ||
        document.pages.front().folds || projection.hasEdits() || document.options.boundary ||
        !layers.diagnostics.contains("sides") || !canvas.crop.contains("layer_page_check"))
        return canvas;
    const auto &check = canvas.crop.at("layer_page_check");
    if (!check.value("clear_print", false) ||
        !check.value("paper_corroborates_layer_page", false) ||
        !check.contains("content_bounds_flat") || check.at("content_bounds_flat").size() != 2)
        return canvas;
    const double width = (canvas.size.width - 1.) / canvas.ppu;
    const double height = (canvas.size.height - 1.) / canvas.yppu;
    const double scale = kBindingWidth / width;
    if (!(height * scale >= 900. && height * scale < 2100.))
        return canvas;
    for (const auto side : {CropSide::Left, CropSide::Right}) {
        const auto &sides = layers.diagnostics.at("sides");
        const auto key = sideName(side);
        if (!sides.contains(key))
            continue;
        const auto &found = sides.at(key);
        if (found.value("leaf_choice", "") != "background beyond" || !found.contains("leaf"))
            continue;
        const auto &leaf = found.at("leaf");
        const double ratio = numberAt(leaf, "ratio");
        if (!(ratio >= .48 && ratio <= .85 && numberAt(leaf, "hue_step") >= 14. &&
              numberAt(leaf, "support") >= .62))
            continue;
        const bool left = side == CropSide::Left;
        Canvas view;
        view.origin = canvas.origin - cv::Point2d(left ? kBindingMargin / scale : 0., 0.);
        view.ppu = scale;
        view.size = {kBindingWidth + kBindingMargin, cvRound(height * scale) + 1};
        view.yppu = (view.size.height - 1.) / height;
        auto frame =
            renderRows(analysisPixels(document), projection, 1., view, 0, view.size.height);
        if (left)
            cv::flip(frame, frame, 1);
        const auto kept = repairedBinding(frame);
        if (kept.empty())
            continue;
        const int add = cvFloor((kept.width - kBindingWidth) * canvas.ppu / scale);
        const int top = cvCeil(kept.y * canvas.yppu / view.yppu);
        const int bottom = cvCeil((view.size.height - kept.br().y) * canvas.yppu / view.yppu);
        if (add <= 0 || top + bottom >= canvas.size.height)
            continue;
        const auto &marks = check.at("content_bounds_flat");
        if ((top && canvas.origin.y + (top + 2.) / canvas.yppu >= marks[0][1].get<double>()) ||
            (bottom &&
             canvas.origin.y + height - (bottom + 2.) / canvas.yppu <= marks[1][1].get<double>()))
            continue;
        canvas.origin += cv::Point2d(left ? -add / canvas.ppu : 0., top / canvas.yppu);
        canvas.size += cv::Size(add, -top - bottom);
        if (canvas.crop.contains("protected_content_bounds_flat")) {
            auto &bounds = canvas.crop.at("protected_content_bounds_flat");
            const double last = canvas.origin.y + (canvas.size.height - 1.) / canvas.yppu;
            if (bounds[0][1] < canvas.origin.y || bounds[1][1] > last) {
                report["engines_protected_content_bounds_flat"] = bounds;
                bounds[0][1] = std::max(bounds[0][1].get<double>(), canvas.origin.y);
                bounds[1][1] = std::min(bounds[1][1].get<double>(), last);
            }
        }
        report["binding_pixels"] = {{key, add}, {"top", -top}, {"bottom", -bottom}};
        break;
    }
    return canvas;
}
Canvas printedEdgeCrop(const Document &document, const detail::PageProjection &projection,
                       const detail::CanvasGeometry &geometry, const PaperOutline &paper,
                       Canvas canvas, nlohmann::json &report) {
    using namespace detail;
    if (document.pages.size() != 1 || projection.hasEdits() ||
        !canvas.crop.contains("interior_bounds_flat") || paper.confidence < .75)
        return canvas;
    const auto &fit = document.pages.front();
    if (!fit.evidence || fit.folds || !fit.staves.empty())
        return canvas;
    const bool frame = fit.model.diagnostics.contains("paired_frame_alignment") &&
                       paper.diagnostics.contains("paired_frame_sides");
    const double native = canvasForGeometry(geometry, Options{}).ppu * document.analysis_scale;
    const double unit = native * std::min((canvas.size.width - 1.) / canvas.ppu,
                                          (canvas.size.height - 1.) / canvas.yppu);
    const double guard = canvas.crop.value("inward_guard_flat", 0.) * native;
    if (!(unit >= 900. && unit < 20000.) || (!frame && guard < .003 * unit))
        return canvas;
    const auto marks = canvas.crop.at("protected_content_bounds_flat");
    const int width = cvRound(frame ? .006 * unit : std::min(.004 * unit, .5 * guard));
    if (width < 3 || paper.boundary.size() < 3)
        return canvas;
    const cv::Mat source = analysisPixels(document);
    std::vector<cv::Point2f> outline(paper.boundary.begin(), paper.boundary.end());
    for (const auto side : kCropSides) {
        if (frame &&
            fit.model.diagnostics.at("paired_frame_alignment").value("unpaired_side", "") ==
                sideName(side))
            continue;
        const bool horizontal = horizontalSide(side), low = lowSide(side);
        const auto first = canvas.origin;
        const auto last = first + cv::Point2d((canvas.size.width - 1.) / canvas.ppu,
                                              (canvas.size.height - 1.) / canvas.yppu);
        const auto edge = low ? first : last;
        const double at = horizontal ? edge.y : edge.x;
        const double length = horizontal ? last.x - first.x : last.y - first.y;
        if (!(length > 0. && length * native < 20000.))
            continue;
        if (!frame) {
            const double mark = marks[low ? 0 : 1][horizontal ? 1 : 0].get<double>();
            if (std::abs(mark - at) * native > guard + 1.)
                continue;
            const double outer = at + (low ? -width : width) / native;
            bool outside = false;
            for (int k = 0; k <= 128 && !outside; ++k) {
                const double offset = k * length / 128.;
                const cv::Point2d p = horizontal ? cv::Point2d(first.x + offset, outer)
                                                 : cv::Point2d(outer, first.y + offset);
                const auto point = projection.forward(p);
                outside = !std::isfinite(point.x) || !std::isfinite(point.y) ||
                          cv::pointPolygonTest(outline, cv::Point2f(point), true) < -1.;
            }
            if (outside)
                continue;
        }
        Canvas strip;
        const int along = cvRound(length * native) + 1;
        const double start = at - (low ? width : 2 * width - 1) / native;
        strip.origin = horizontal ? cv::Point2d(first.x, start) : cv::Point2d(start, first.y);
        strip.size = horizontal ? cv::Size(along, 3 * width) : cv::Size(3 * width, along);
        strip.ppu = horizontal ? (along - 1.) / length : native;
        strip.yppu = horizontal ? native : (along - 1.) / length;
        auto band = renderRows(source, projection, 1., strip, 0, strip.size.height);
        if (!horizontal)
            cv::transpose(band, band);
        if (!low)
            cv::flip(band, band, 0);
        const int inset = printedEdgeInset(band, frame);
        const double density = horizontal ? canvas.yppu : canvas.ppu;
        const int pixels = cvRound(inset * density / native);
        if (pixels) {
            const double to = at + (low ? pixels : -pixels) / density;
            canvas = movedSide(std::move(canvas), side, to);
            report["printed_edge_pixels"][sideName(side)] = -pixels;
            if (frame && pixels > 0) {
                auto &bounds = canvas.crop.at("protected_content_bounds_flat");
                auto &bound = bounds[low ? 0 : 1][horizontal ? 1 : 0];
                if (low ? bound.get<double>() < to : bound.get<double>() > to) {
                    report["engines_protected_content_bounds_flat"] = marks;
                    bound = to;
                }
            }
        }
    }
    return canvas;
}

Canvas evidenceCheckedCrop(const Document &document, std::size_t page, Canvas engines,
                           const std::function<std::optional<cv::Rect2d>()> &classic_crop,
                           const PaperOutline *physical, const LayerMeasurements &layers,
                           const RenderOptions &options, detail::PreparedRenderPage &prepared,
                           const PipelineCallbacks &callbacks,
                           const std::optional<cv::Rect2d> &stage1_page = std::nullopt,
                           const detail::EvidenceView *marks_view = nullptr,
                           bool for_content = false) {
    using namespace detail;
    if (!checkedCrop(engines))
        return engines;
    const bool content = contentCrop(options.crop);
    const auto evidence =
        pageEvidence(document, page, physical, layers, prepared, callbacks, content || for_content);
    const std::vector<Evidence> *models = &evidence->evidence;
    std::shared_ptr<const PreparedEvidence> content_evidence;
    std::vector<Evidence> with_content;
    if (content && !evidence->view.bgr.empty()) {
        content_evidence = contentEvidence(*evidence, prepared, callbacks);
        with_content = evidence->evidence;
        with_content.insert(with_content.end(), content_evidence->evidence.begin(),
                            content_evidence->evidence.end());
        models = &with_content;
    }
    if (evidence->view.bgr.empty() || models->empty())
        return engines;
    checkCancelled(callbacks);
    const auto &projection = *prepared.projection;
    const cv::Rect2d box = cropRectangle(engines);
    const auto canvas_geometry = canvasGeometry(document, prepared, callbacks);
    const auto apply = [&](const CropChecks &checks) {
        nlohmann::json report = {
            {"models", !models->empty()},
            {"sources", nlohmann::json::array()},
            {"seconds", evidence->seconds + (content_evidence ? content_evidence->seconds : 0.)},
            {"checks", checksReport(checks)}};
        for (const auto &source : *models)
            report["sources"].push_back(evidenceReport(source));
        Canvas canvas = engines;
        for (const auto &correction : checks.corrections)
            canvas = movedSide(std::move(canvas), correction.side, correction.to);
        if (content) {
            std::array<bool, 4> trimmed{}, capped{};
            for (const auto &correction : checks.corrections) {
                const auto s = static_cast<std::size_t>(correction.side);
                capped[s] = capped[s] || correction.check == "fold crossed";
                trimmed[s] = trimmed[s] || correction.to != correction.from;
            }
            std::optional<cv::Rect2d> accepted;
            const auto outlying = checks.report.value("layers", nlohmann::json::object())
                                      .value("outlying_flat", nlohmann::json());
            if (outlying.is_array() && outlying.size() == 4)
                accepted =
                    cv::Rect2d(cv::Point2d(outlying[0].get<double>(), outlying[1].get<double>()),
                               cv::Point2d(outlying[2].get<double>(), outlying[3].get<double>()));
            nlohmann::json added = nlohmann::json::object();
            canvas = glyphExactSides(document, projection, *canvas_geometry, std::move(canvas),
                                     trimmed, capped, accepted, stage1_page, added);
            if (!added.empty())
                report["glyph_exact_pixels"] = added;
        }
        if (options.crop == "tight" && checks.corrections.empty() &&
            engines.crop.value("content_conflict", false)) {
            const auto check = engines.crop.value("layer_page_check", nlohmann::json::object());
            const auto bounds = check.value("content_bounds_flat", nlohmann::json());
            if (check.value("clear_print", false) && bounds.is_array() && bounds.size() == 2) {
                const cv::Rect2d marks(
                    cv::Point2d(bounds[0][0].get<double>(), bounds[0][1].get<double>()),
                    cv::Point2d(bounds[1][0].get<double>(), bounds[1][1].get<double>()));
                const std::array<bool, 4> sides{
                    marks.x<box.x, marks.y<box.y, marks.br().x> box.br().x, marks.br().y> box.br()
                        .y};
                nlohmann::json added = nlohmann::json::object();
                canvas = glyphExactSides(document, projection, *canvas_geometry, std::move(canvas),
                                         sides, {}, marks, {}, added, true);
                if (!added.empty())
                    report["glyph_exact_pixels"] = added;
            }
        }
        if (options.crop == "tight" && !for_content && physical && checks.corrections.empty() &&
            engines.crop.contains("layer_page_rejected") &&
            engines.crop.contains("protected_content_bounds_flat") &&
            !engines.crop.value("content_conflict", false) &&
            engines.crop.value("layer_page_check", nlohmann::json::object())
                .value("clear_print", false))
            canvas = printedEdgeCrop(document, projection, *canvas_geometry, *physical,
                                     std::move(canvas), report);
        if (options.crop == "tight" && !for_content && checks.corrections.empty())
            canvas = facingPrint(document, page, projection, layers, std::move(canvas), report);
        if (options.crop == "tight" && !for_content && checks.corrections.empty() &&
            engines.origin == canvas.origin && engines.size == canvas.size)
            canvas = pairedMusicEdges(document, page, projection, *canvas_geometry,
                                      std::move(canvas), report);
        if (options.crop == "tight" && !for_content && engines.origin.x == canvas.origin.x &&
            engines.size.width == canvas.size.width)
            canvas = folioCrop(document, projection, *canvas_geometry, std::move(canvas), report);
        if (options.crop == "tight" && !for_content && checks.corrections.empty() &&
            engines.origin == canvas.origin && engines.size == canvas.size)
            canvas = repairedGutter(document, projection, layers, std::move(canvas), report);
        if (options.crop == "tight" && !for_content && checks.corrections.empty() &&
            engines.origin == canvas.origin && engines.size == canvas.size)
            canvas =
                sampledPaper(document, projection, *canvas_geometry, std::move(canvas), report);
        if (canvas.origin == engines.origin && canvas.size == engines.size) {
            Canvas kept = engines;
            kept.crop["evidence"] = report;
            return kept;
        }
        const auto last = canvas.origin + cv::Point2d((canvas.size.width - 1.) / canvas.ppu,
                                                      (canvas.size.height - 1.) / canvas.yppu);
        canvas.crop["bounds_flat"] = {point(canvas.origin), point(last)};
        report["engines_bounds_flat"] = engines.crop.at("bounds_flat");
        report["engines_size"] = {engines.size.width, engines.size.height};
        if (canvas.crop.contains("content_bounds_flat"))
            canvas.crop["content_bounds_flat"] = canvas.crop["bounds_flat"];
        if (canvas.crop.contains("no_op"))
            canvas.crop["no_op"] = false;
        canvas.crop["evidence"] = report;
        return canvas;
    };
    std::vector<cv::Rect2d> staff_boxes;
    const auto &fit = document.pages.at(page);
    const auto unfitted =
        uncorrected(fit) ? unfittedStaves(document, prepared, callbacks) : nullptr;
    for (const auto &staff : unfitted ? *unfitted : fit.staves) {
        std::vector<cv::Point2d> points;
        for (std::size_t i = 0; i < staff.x.size() && i < staff.y.size(); ++i)
            for (const int line : {0, 4})
                if (std::isfinite(staff.x[i]) && std::isfinite(staff.y[i][line]))
                    points.emplace_back(staff.x[i], staff.y[i][line]);
        if (staff.left)
            points.push_back(*staff.left);
        if (staff.right)
            points.push_back(*staff.right);
        const auto flat = flatPoints(projection, points);
        if (flat.size() >= 2)
            staff_boxes.push_back(pointsBox(flat));
    }
    const bool rejected = engines.crop.contains("layer_page_rejected");
    const bool folds_bound_page = physical && physical->diagnostics.contains("clipped_at_folds");
    if (content) {
        ContentInputs inputs;
        inputs.page_bounds = stage1_page;
        inputs.scan_page = scannedPage(document, physical, prepared);
        inputs.page = contentPage(document, projection, layers, physical, prepared, rejected);
        inputs.classic_box = classic_crop;
        if (physical && physical->boundary.size() >= 3)
            inputs.paper = flatPoints(projection, physical->boundary);
        inputs.staves = staff_boxes;
        inputs.beyond_caps = evidence->beyond_folds.empty()
                                 ? cv::Mat::zeros(evidence->view.grid.size, CV_8U)
                                 : evidence->beyond_folds.clone();
        if (inputs.page.size() < 3)
            return apply(CropChecks{});
        const cv::Rect2d page_box = pointsBox(inputs.page);
        CheckInputs page_inputs;
        page_inputs.page = inputs.page;
        page_inputs.beyond_folds = evidence->beyond_folds;
        page_inputs.folds_bound_page = folds_bound_page;
        page_inputs.tight = false;
        page_inputs.staves = staff_boxes;
        CropCheckRules caps_only;
        caps_only.background_inside = caps_only.print_cut = caps_only.better_engine = false;
        const auto caps = checkCrop(evidence->view, page_box, page_inputs, *models, caps_only);
        const auto &grid = evidence->view.grid;
        for (const auto &correction : caps.corrections) {
            const int column = int(std::lround(grid.pixel({correction.to, 0.}).x));
            if (correction.side == CropSide::Left)
                inputs.beyond_caps.colRange(0, std::clamp(column, 0, grid.size.width)).setTo(255);
            else if (correction.side == CropSide::Right)
                inputs.beyond_caps
                    .colRange(std::clamp(column + 1, 0, grid.size.width), grid.size.width)
                    .setTo(255);
        }
        const EvidenceView fine =
            marks_view ? *marks_view
                       : contentMarksView(document, prepared, page_box, box, callbacks);
        return apply(checkContent(evidence->view, fine, box, inputs, *models));
    }
    CheckInputs inputs;
    if (engines.crop.contains("physical_boundary_flat"))
        for (const auto &point : engines.crop["physical_boundary_flat"])
            if (point.is_array() && point.size() == 2 && point[0].is_number() &&
                point[1].is_number())
                inputs.page.emplace_back(point[0].get<double>(), point[1].get<double>());
    if (physical)
        inputs.classic = flatPoints(projection, physical->boundary);
    if (!rejected)
        inputs.layer = flatPoints(projection, layers.outline);
    inputs.classic_crop = classic_crop;
    inputs.beyond_folds = evidence->beyond_folds;
    inputs.folds_bound_page = folds_bound_page;
    inputs.tight = options.crop == "tight";
    inputs.clipped_cover = !for_content && document.pages.size() == 1 && !fit.folds &&
                           fit.evidence && !projection.hasEdits() && !projection.keystone() &&
                           engines.crop.value("content_conflict", false);
    inputs.staves = staff_boxes;
    inputs.marks = [&]() -> std::vector<cv::Point2d> {
        try {
            const auto marks =
                rejected && physical
                    ? cachedMeasurement(
                          prepared, prepared.content,
                          [&] {
                              return measurePreparedContent(document, document.pages.at(page),
                                                            *physical, projection, callbacks);
                          },
                          callbacks)
                    : cachedMeasurement(
                          prepared, prepared.layer_content[1],
                          [&] {
                              return measureLayerContent(
                                  document, document.pages.at(page), layers, projection, true,
                                  physical,
                                  engines.crop.value("layer_page_check", nlohmann::json::object())
                                      .value("layer_page_bounded_by_paper", false),
                                  callbacks, &prepared);
                          },
                          callbacks);
            if (marks->geometry)
                return marks->geometry->protected_samples;
        } catch (const PaperAreaNotFound &) {
        }
        return {};
    };
    CropCheckRules rules;
    if (rejected && physical &&
        (physical->diagnostics.contains("paired_frame_sides") ||
         physical->diagnostics.contains("projecting_frame"))) {
        rules.background_inside = false;
        rules.other_page = false;
        rules.better_engine = false;
    }
    if (!rejected && layers.diagnostics.contains("page_support") &&
        layers.diagnostics.at("page_support").contains("document_frame"))
        rules.other_page = false;
    return apply(checkCrop(evidence->view, box, inputs, *models, rules));
}
Canvas planLayerCrop(const Document &document, std::size_t page, Canvas canvas,
                     const detail::Options &combined, const RenderOptions &options,
                     detail::PreparedRenderPage &prepared, const PipelineCallbacks &given,
                     bool stage1 = false) {
    using namespace detail;
    Canvas planned;
    runIsolated([&] {
        std::mutex callback_mutex;
        const auto callbacks = serializedCallbacks(given, callback_mutex);
        const bool content = contentCrop(options.crop);
        std::shared_ptr<const PaperOutline> physical;
        std::shared_ptr<const LayerMeasurements> layers;
        std::optional<EvidenceView> marks_view;
        std::atomic<bool> ended{false};
        auto beside_callbacks = callbacks;
        beside_callbacks.cancelled = [&] {
            return ended.load() || (callbacks.cancelled && callbacks.cancelled());
        };
        TasksBeside beside;
        const struct End {
            std::atomic<bool> &ended;
            TasksBeside &beside;
            ~End() {
                ended = true;
                beside.wait();
            }
        } end{ended, beside};
        try {
            physical = cachedMeasurement(
                prepared, prepared.paper,
                [&] { return measureCropPaper(document, page, callbacks); }, callbacks);
        } catch (const PaperAreaNotFound &) {
        }
        if (!stage1 && physical && paperChecksLayers(*physical))
            beside.run([&] {
                prefetchMeasurement(prepared, prepared.content, [&] {
                    return measurePreparedContent(document, document.pages.at(page), *physical,
                                                  *prepared.projection, beside_callbacks);
                });
            });
        layers = cachedLayers(prepared, callbacks, [&] {
            return measureLayersWithPaper(document, page, physical.get(), callbacks);
        });
        checkCancelled(callbacks);
        if (!stage1 && (physical || layers->outline.size() >= 3))
            beside.run([&] {
                prefetchMeasurement(prepared, prepared.page_evidence, [&] {
                    return measurePageEvidence(document, page, physical.get(), *layers, prepared,
                                               beside_callbacks, content);
                });
            });
        const Canvas uncropped = canvas;
        auto unframed_combined = combined;
        unframed_combined.extra_crop_margin = 0;
        auto unframed = options;
        unframed.extra_crop_margin = 0;
        const auto check =
            layerPageCheck(document, page, *layers, physical.get(), prepared, callbacks);
        if (!stage1 && content && !paperInstead(physical.get(), *layers, check, options)) {
            const bool within_paper = check && check->bound;
            for (const bool handwriting : {true, false})
                if (handwriting || !options.content_handwriting)
                    beside.run([&, handwriting, within_paper] {
                        prefetchMeasurement(
                            prepared, prepared.layer_content[handwriting ? 1 : 0], [&] {
                                return measureLayerContent(
                                    document, document.pages.at(page), *layers,
                                    *prepared.projection, handwriting, physical.get(), within_paper,
                                    beside_callbacks, &prepared);
                            });
                    });
        }
        canvas = engineLayerCrop(document, page, canvas, unframed_combined, unframed, prepared,
                                 physical, layers, check, callbacks);
        if (boundedCanvas(document, prepared, callbacks))
            canvas = croppedWithin(std::move(canvas), uncropped);
        const bool rejected = canvas.crop.contains("layer_page_rejected");
        const auto classic_crop = [&, rejected]() -> std::optional<cv::Rect2d> {
            if (!physical || rejected)
                return std::nullopt;
            try {
                const auto classic = planClassicCrop(document, page, uncropped, unframed_combined,
                                                     unframed, prepared, callbacks);
                if (classic.crop.contains("bounds_flat") && !classic.crop.value("no_op", false) &&
                    !classic.crop.value("blank", false))
                    return cropRectangle(classic);
            } catch (const PaperAreaNotFound &) {
            }
            return std::nullopt;
        };
        std::optional<cv::Rect2d> stage1_page;
        if (content) {
            if (checkedCrop(canvas))
                if (const auto points = contentPage(document, *prepared.projection, *layers,
                                                    physical.get(), prepared, rejected);
                    points.size() >= 3)
                    beside.run([&, page_box = pointsBox(points), box = cropRectangle(canvas)] {
                        try {
                            marks_view = contentMarksView(document, prepared, page_box, box,
                                                          beside_callbacks);
                        } catch (...) {
                        }
                    });
            std::array<bool, 4> facing{};
            if (document.pages.size() == 2)
                facing[static_cast<std::size_t>(page == 0 ? CropSide::Right : CropSide::Left)] =
                    true;
            const std::array<const char *, 2> modes{"tight", "loose"};
            std::array<std::optional<Canvas>, 2> crops;
            parallelTasks(2, [&](int m) {
                auto mode_options = options;
                mode_options.crop = modes[static_cast<std::size_t>(m)];
                mode_options.extra_crop_margin = 0;
                crops[static_cast<std::size_t>(m)] =
                    unrotatedPlan(document, page, mode_options, prepared, callbacks, false);
            });
            std::optional<cv::Rect2d> together;
            for (const auto &crop : crops) {
                if (!crop || !crop->crop.contains("bounds_flat"))
                    continue;
                const cv::Rect2d rect = cropRectangle(*crop);
                together = together ? (*together | rect) : rect;
                const auto checks = crop->crop.value("evidence", nlohmann::json::object())
                                        .value("checks", nlohmann::json::object());
                for (const auto &correction : checks.value("corrections", nlohmann::json::array()))
                    if (correction.value("check", "") == "other page")
                        for (const auto side : kCropSides)
                            if (correction.value("side", "") == sideName(side))
                                facing[static_cast<std::size_t>(side)] = true;
            }
            if (together && std::any_of(facing.begin(), facing.end(), [](bool f) { return f; })) {
                const cv::Point2d low = uncropped.origin,
                                  high = uncropped.origin +
                                         cv::Point2d((uncropped.size.width - 1.) / uncropped.ppu,
                                                     (uncropped.size.height - 1.) / uncropped.yppu);
                const auto faces = [&](CropSide side) {
                    return facing[static_cast<std::size_t>(side)];
                };
                stage1_page = cv::Rect2d(
                    cv::Point2d(faces(CropSide::Left) ? together->x : std::min(low.x, together->x),
                                faces(CropSide::Top) ? together->y : std::min(low.y, together->y)),
                    cv::Point2d(faces(CropSide::Right) ? together->br().x
                                                       : std::max(high.x, together->br().x),
                                faces(CropSide::Bottom) ? together->br().y
                                                        : std::max(high.y, together->br().y)));
            }
            beside.wait();
        }
        planned = evidenceCheckedCrop(document, page, std::move(canvas), classic_crop,
                                      physical.get(), *layers, options, prepared, callbacks,
                                      stage1_page, marks_view ? &*marks_view : nullptr, stage1);
    });
    return expandedCropCanvas(std::move(planned), options.extra_crop_margin);
}
Canvas planClassicCrop(const Document &document, std::size_t page, Canvas canvas,
                       const detail::Options &combined, const RenderOptions &options,
                       detail::PreparedRenderPage &prepared, const PipelineCallbacks &callbacks) {
    using namespace detail;
    const auto &projection = *prepared.projection;
    const auto paper = cachedMeasurement(
        prepared, prepared.paper, [&] { return measureCropPaper(document, page, callbacks); });
    checkCancelled(callbacks);
    if (contentCrop(options.crop)) {
        const auto content = cachedMeasurement(prepared, prepared.content, [&] {
            return measurePreparedContent(document, document.pages.at(page), *paper, projection,
                                          callbacks);
        });
        canvas = contentCropCanvas(canvas, content->content, projection, document.analysis_scale,
                                   combined, content->geometry ? &*content->geometry : nullptr);
    } else {
        const auto measured = cachedMeasurement(prepared, prepared.physical_geometry, [&] {
            return measurePhysicalCrop(*paper, projection, callbacks);
        });
        const bool interior_tight =
            options.crop == "tight" && !paper->diagnostics.value("frame_filled", false);
        const char *enclosing = nullptr;
        std::shared_ptr<const InteriorCrop> interior;
        std::shared_ptr<const PreparedContentCrop> content;
        if (interior_tight) {
            try {
                content = cachedMeasurement(prepared, prepared.content, [&] {
                    return measurePreparedContent(document, document.pages.at(page), *paper,
                                                  projection, callbacks);
                });
            } catch (const PaperAreaNotFound &) {
            }
            interior = cachedMeasurement(prepared, prepared.classic_interior_crop, [&] {
                return measureInteriorCrop(*measured, callbacks,
                                           content && content->geometry ? &*content->geometry
                                                                        : nullptr);
            });
            const double area = interior->rectangle.area();
            if (!(area > 0.) || (interior->filled_area > 0 && area < .7 * interior->filled_area))
                enclosing = "the rectangle inside the paper would keep less than 70% of it";
            else if (interior->content_conflict)
                enclosing = "no rectangle inside the paper holds all of its marks";
        }
        if (interior_tight && !enclosing) {
            canvas = cropCanvas(canvas, *paper, projection, combined, measured.get(),
                                interior.get(), callbacks);
            if (content)
                canvas.crop["detection"]["protected_content"] = content->content.diagnostics;
        } else {
            canvas =
                classicCropCanvas(canvas, *paper, projection, combined, measured.get(), callbacks);
            if (enclosing)
                canvas.crop["enclosing_because"] = enclosing;
        }
    }
    if (paper->diagnostics.contains("light_print_scan") && !canvas.crop.is_null())
        canvas.crop["light_print_scan"] = true;
    if (croppedToPage(canvas)) {
        canvas.page_mask = *cachedMeasurement(prepared, prepared.page_mask, [&] {
            return outlinePageMask(analysisSize(document), paper->boundary);
        });
        canvas.crop["page_mask"] = "paper outline";
    }
    return canvas;
}
std::optional<Canvas> unrotatedPlan(const Document &document, std::size_t page,
                                    const RenderOptions &options,
                                    detail::PreparedRenderPage &prepared,
                                    const PipelineCallbacks &callbacks, bool asked) {
    using namespace detail;
    auto inputs = planInputs(options);
    inputs.height *= document.pages.at(page).model.height_scale;
    return cachedPlan(
        prepared, planKey(document, page, inputs), asked, [&]() -> std::optional<Canvas> {
            const auto combined = combinedOptions(document, inputs);
            const auto &fit = document.pages.at(page);
            auto canvas = uncroppedCanvas(document, page, combined, callbacks);
            checkCancelled(callbacks);
            if (fit.custom_crop_active && fit.custom_crop)
                return planCustomCrop(document, page, canvas, inputs, prepared, callbacks);
            if (fit.custom_crop_active || inputs.crop.empty())
                return canvas;
            try {
                checkCancelled(callbacks);
                auto cropped = inputs.layer_crops
                                   ? planLayerCrop(document, page, canvas, combined, inputs,
                                                   prepared, callbacks)
                                   : planClassicCrop(document, page, canvas, combined, inputs,
                                                     prepared, callbacks);
                if (boundedCanvas(document, prepared, callbacks))
                    cropped = croppedWithin(std::move(cropped), canvas);
                return cropped;
            } catch (const PaperAreaNotFound &) {
                return std::nullopt;
            }
        });
}
} // namespace

std::vector<NonMusicLine> detail::nonMusicLines(const cv::Mat &gray,
                                                const std::vector<StaffTrace> &staves) {
    std::vector<StaffBand> bands;
    for (const auto &staff : staves)
        if (staff.spacing() > 0. && staff.x.size() >= 2)
            bands.emplace_back(staff);
    return detectNonMusicLines(gray, [&](cv::Point2d point) {
        return std::any_of(bands.begin(), bands.end(),
                           [&](const auto &band) { return band.contains(point); });
    });
}

PaperOutline detail::measureCropPaper(const Document &document, std::size_t page,
                                      const PipelineCallbacks &callbacks) {
    const auto analysis = analysisPixels(document);
    const auto &fit = document.pages.at(page);
    const bool check_bed = document.pages.size() == 1 && fit.staves.empty() && !fit.folds &&
                           !fit.seen_by_facing && !fit.custom_crop_active && !fit.keystone &&
                           std::none_of(fit.controls.begin(), fit.controls.end(),
                                        [](const auto &point) { return point.edited; });
    cv::Rect frame;
    const auto &model = fit.model.diagnostics;
    if (check_bed && lightPrintOnBlack(grayPixels(document)) &&
        bilevelPixels(sourceImage(document).bgr)) {
        PaperOutline paper;
        paper.boundary = perimeter({0., 0., analysis.cols - 1., analysis.rows - 1.}, 128);
        paper.confidence = 1.;
        paper.uncertainty_px = 0.;
        paper.diagnostics = {{"frame_filled", true}, {"light_print_scan", true}};
        return paper;
    }
    if (check_bed && model.contains("projecting_frame")) {
        const auto box = model.at("projecting_frame").get<std::array<int, 4>>();
        frame = {box[0], box[1], box[2], box[3]};
    }
    const auto finish = [&](PaperOutline paper) {
        auto clipped = clippedAtFolds(document, page, analysis, std::move(paper), callbacks);
        if (check_bed && clipped.diagnostics.contains("clipped_at_folds") &&
            !clipped.diagnostics.contains("platen_strip") && clipped.boundary.size() >= 3 &&
            outlineArea(clipped.boundary) < .17 * analysis.total())
            checkPlatenOutline(analysis, clipped, frame);
        return clipped;
    };
    PaperOutline outline;
    try {
        outline = detectedPaper(document, page, analysis, callbacks);
    } catch (const PaperAreaNotFound &) {
        if (!check_bed)
            throw;
        checkPlatenOutline(analysis, outline, frame);
        if (outline.boundary.empty())
            throw;
        return finish(std::move(outline));
    }
    if (check_bed) {
        checkPlatenOutline(analysis, outline, frame);
        if (fit.evidence && fit.evidence->reference_boundary == "paper edges")
            checkPairedFrame(analysis, fit.evidence->page_edges, outline);
    }
    return finish(std::move(outline));
}

Canvas planCanvas(const Document &document, std::size_t page, const RenderOptions &options,
                  const PipelineCallbacks &callbacks) {
    using namespace detail;
    checkCancelled(callbacks);
    validateRenderOptions(options);
    if (singlePixelTiff(document))
        return passthroughCanvas(document, combinedOptions(document, RenderOptions{}));
    const auto combined = combinedOptions(document, options);
    if (directPassthrough(document, options))
        return rotatedCanvas(passthroughCanvas(document, combined), options.quarter_turns);
    const auto prepared = preparedPage(*document.render_cache, document, page, callbacks);
    auto canvas = unrotatedPlan(document, page, options, *prepared, callbacks, true);
    if (!canvas) {
        auto uncropped = options;
        uncropped.crop.clear();
        uncropped.quarter_turns = 0;
        canvas = planCanvas(document, page, uncropped, callbacks);
        canvas->warnings.push_back(Message("No page area could be identified for auto-crop."));
        canvas->crop_failure_code = "NO_PAGE_AREA";
    }
    checkCancelled(callbacks);
    return rotatedCanvas(*canvas, options.quarter_turns);
}
cv::Size customCropSize(const Canvas &uncropped, const std::array<double, 4> &bounds,
                        const RenderOptions &options) {
    using namespace detail;
    Canvas canvas;
    canvas.ppu = uncropped.ppu;
    canvas.yppu = uncropped.yppu;
    return rotatedCanvas(customCropCanvas(canvas, bounds, options), options.quarter_turns).size;
}
Canvas pageCanvas(const Document &document, std::size_t page) {
    using namespace detail;
    return uncroppedCanvas(document, page, combinedOptions(document, RenderOptions{}), {});
}

namespace {
void reportWarnings(const Canvas &canvas, const PipelineCallbacks &callbacks) {
    for (const auto &message : canvas.warnings)
        if (callbacks.warning)
            callbacks.warning(message);
}
cv::Mat passthroughRegion(const Document &document, const RenderOptions &options, cv::Size full,
                          cv::Rect region, cv::Size size, const PipelineCallbacks &callbacks) {
    using namespace detail;
    const auto image = sourceImage(document);
    const auto pixels =
        rotatedPixels(image.bgr, singlePixelTiff(document) ? 0 : options.quarter_turns);
    return resizedRegion(pixels, full, region, size, callbacks, keptPyramid(image, pixels));
}
cv::Mat takeAlpha(cv::Mat &pixels) {
    cv::Mat alpha;
    if (pixels.channels() == 4) {
        cv::extractChannel(pixels, alpha, 3);
        cv::cvtColor(pixels, pixels, cv::COLOR_BGRA2BGR);
    }
    return alpha;
}
} // namespace

Preview renderPreview(const Document &document, std::size_t page, const RenderOptions &options,
                      cv::Size maximum, const PipelineCallbacks &callbacks) {
    using namespace detail;
    if (maximum.width < 1 || maximum.height < 1)
        throw std::invalid_argument("preview size must be positive");
    checkCancelled(callbacks);
    const auto &fit = document.pages.at(page);
    auto canvas = planCanvas(document, page, options, callbacks);
    const auto prepared = preparedProjection(document, page);
    const auto &projection = *prepared;
    reportWarnings(canvas, callbacks);
    cv::Mat pixels;
    cv::Size output_size = canvas.size;
    if (directPassthrough(document, options)) {
        const auto planned = canvas;
        canvas = reducedCanvas(planned, maximum.width, maximum.height);
        pixels = passthroughRegion(document, options, planned.size, {{0, 0}, planned.size},
                                   canvas.size, callbacks);
    } else if (options.diagnostic && canvas.crop.is_null()) {
        auto annotated = overlay(grayPixels(document), fit.staves, projection, fit.evidence);
        canvas.size = scaledSize(combinedOptions(document, options), sourceSize(document));
        canvas = rotatedCanvas(canvas, options.quarter_turns);
        output_size = canvas.size;
        annotated = rotatedPixels(annotated, options.quarter_turns);
        canvas = reducedCanvas(canvas, maximum.width, maximum.height);
        cv::resize(annotated, pixels, canvas.size, 0, 0, cv::INTER_AREA);
    } else {
        const auto planned = canvas;
        canvas = reducedCanvas(canvas, maximum.width, maximum.height);
        if (options.diagnostic) {
            auto annotated = overlay(grayPixels(document), fit.staves, projection, fit.evidence);
            pixels = render(annotated, projection, 1., canvas, callbacks, nullptr, options.gpu);
        } else {
            const auto backdrop =
                cropBackdrop(document, projection, planned, canvas, options, page);
            const auto image = sourceImage(document);
            pixels = render(image.bgr, projection, document.analysis_scale, canvas, callbacks,
                            backdrop ? &*backdrop : nullptr, options.gpu, image.pyramid.get());
        }
    }
    checkCancelled(callbacks);
    auto warnings = canvas.warnings;
    auto alpha = takeAlpha(pixels);
    return {std::move(pixels), std::move(alpha), std::move(canvas), std::move(warnings),
            output_size};
}
Preview renderRegion(const Document &document, std::size_t page, const RenderOptions &options,
                     cv::Rect region, double density, const PipelineCallbacks &callbacks) {
    using namespace detail;
    if (!(density > 0. && density <= 1.))
        throw std::invalid_argument("region density must be above 0 and at most 1");
    if (options.diagnostic)
        throw std::invalid_argument("diagnostic renders have no regions");
    checkCancelled(callbacks);
    const auto canvas = planCanvas(document, page, options, callbacks);
    reportWarnings(canvas, callbacks);
    region &= cv::Rect({0, 0}, canvas.size);
    if (region.empty())
        throw std::invalid_argument("the region lies outside the output");
    auto part = regionCanvas(canvas, region, density);
    cv::Mat pixels;
    if (directPassthrough(document, options)) {
        pixels = passthroughRegion(document, options, canvas.size, region, part.size, callbacks);
    } else {
        const auto projection = preparedProjection(document, page);
        const auto backdrop = cropBackdrop(document, *projection, canvas, part, options, page);
        const auto image = sourceImage(document);
        pixels = render(image.bgr, *projection, document.analysis_scale, part, callbacks,
                        backdrop ? &*backdrop : nullptr, options.gpu, image.pyramid.get());
    }
    checkCancelled(callbacks);
    auto alpha = takeAlpha(pixels);
    return {std::move(pixels), std::move(alpha), part, canvas.warnings, canvas.size};
}
std::filesystem::path tiffOutputPath(const std::filesystem::path &output) {
    if (detail::tiffSuffixLength(output))
        return output;
    auto path = output;
    return path.replace_extension(".tif");
}
std::filesystem::path defaultOutputPath(const std::filesystem::path &input) {
    auto filename = input.stem();
    filename += ".dewarped.tif";
    return input.parent_path() / filename;
}

namespace {
std::vector<ExportedPage> exportPassthrough(const Document &document, const RenderOptions &options,
                                            const detail::Options &export_options,
                                            const std::filesystem::path &output,
                                            const PipelineCallbacks &callbacks) {
    using namespace detail;
    const auto report_path =
        passthrough(sourceImage(document), export_options, document.assessment, callbacks);
    if (singlePixelTiff(document)) {
        writeOutputFile(
            output, [&](const auto &temporary) { fs::copy_file(document.source_path, temporary); },
            true, {document.source_path});
        if (!report_path.empty()) {
            auto report = json::parse(std::ifstream(report_path));
            report["original_file_preserved"] = true;
            writeFileWhole(report_path, report.dump(2) + "\n");
        }
    }
    const auto reason =
        document.assessment.is_object() ? document.assessment.value("reason", json()) : json();
    return {{output,
             "single",
             planCanvas(document, 0, options).size,
             reason.is_string() ? reason.get<std::string>() : std::string(),
             {}}};
}

struct RenderedPage {
    cv::Mat preview;
    cv::Mat detail_preview;
    cv::Size size;
    nlohmann::json background;
};

RenderedPage writePageImage(const Document &document, const PageResult &fit,
                            const detail::PageProjection &projection, const Canvas &canvas,
                            const detail::Options &page_options, const std::filesystem::path &path,
                            const PipelineCallbacks &callbacks, std::size_t page, bool staged) {
    using namespace detail;
    const auto image = sourceImage(document);
    const auto gray = grayPixels(document);
    const double scale = document.analysis_scale;
    const auto metadata =
        exportMetadata(image.metadata, canvasMagnification(canvas), page_options.quarter_turns);
    const auto writeRows = [&](CanvasRows &rows, int channels) {
        const auto write = staged ? writeTiffRowsUnpublished : writeTiffRows;
        write(
            path, canvas.size, metadata,
            [&](int row, int count) {
                checkCancelled(callbacks);
                return rows.rows(row, count);
            },
            channels);
    };
    RenderedPage rendered;
    rendered.size = canvas.size;
    if (page_options.diagnostic) {
        auto annotated = overlay(gray, fit.staves, projection, fit.evidence);
        if (canvas.crop.is_null()) {
            const auto [pixels, size] =
                writeUnwarped(annotated, image, page_options, path, callbacks, staged);
            rendered.size = size;
            rendered.preview = resizedPreview(pixels, size);
        } else {
            CanvasRows rows(annotated, projection, 1, canvas, nullptr, page_options.gpu, callbacks);
            writeRows(rows, 3);
            rendered.preview = render(annotated, projection, 1, reducedCanvas(canvas, 1400, 1700),
                                      callbacks, nullptr, page_options.gpu);
        }
    } else {
        const auto backdrop =
            cropBackdrop(document, projection, canvas, canvas, page_options, page);
        if (backdrop)
            rendered.background = backdrop->report;
        CanvasRows rows(image.bgr, projection, scale, canvas, backdrop ? &*backdrop : nullptr,
                        page_options.gpu, callbacks, image.pyramid.get());
        writeRows(rows, backdrop && backdrop->transparent ? 4 : 3);
        if (!page_options.diagnostics.empty()) {
            rendered.preview =
                render(image.bgr, projection, scale, reducedCanvas(canvas, 1400, 1700), callbacks,
                       nullptr, page_options.gpu, image.pyramid.get());
            rendered.detail_preview =
                render(image.bgr, projection, scale, detailCanvas(canvas, projection, gray.size()),
                       callbacks, nullptr, page_options.gpu, image.pyramid.get());
        }
    }
    return rendered;
}

Message renderingProgress(int side, bool cropped) {
    if (!cropped)
        return side == 0   ? Message("Rendering single page over the complete photograph…")
               : side == 1 ? Message("Rendering left page over the complete photograph…")
                           : Message("Rendering right page over the complete photograph…");
    return side == 0   ? Message("Rendering single page with physical-paper cropping…")
           : side == 1 ? Message("Rendering left page with physical-paper cropping…")
                       : Message("Rendering right page with physical-paper cropping…");
}

std::vector<ExportedPage> exportPages(const Document &document,
                                      const std::filesystem::path &requested_output,
                                      const std::vector<RenderOptions> &render_options,
                                      const std::vector<AnalysisOptions> &analysis_options,
                                      const std::filesystem::path &diagnostics,
                                      const PipelineCallbacks &callbacks,
                                      const std::vector<bool> &enabled = {}, bool staged = false,
                                      const std::filesystem::path &published = {}) {
    using namespace detail;
    checkCancelled(callbacks);
    const auto output = tiffOutputPath(requested_output);
    if (document.pages.empty() || render_options.size() != document.pages.size() ||
        analysis_options.size() != document.pages.size() ||
        (!enabled.empty() && enabled.size() != document.pages.size()))
        throw std::invalid_argument("page settings do not match the document");
    std::vector<std::size_t> enabled_pages;
    for (std::size_t page = 0; page < document.pages.size(); ++page)
        if (enabled.empty() || enabled[page])
            enabled_pages.push_back(page);
    if (enabled_pages.empty())
        return {};
    for (const auto page : enabled_pages)
        validateRenderOptions(render_options[page]);
    const auto &options = render_options.front();
    const auto export_options = combinedOptions(
        document, singlePixelTiff(document) ? RenderOptions{} : options, output, diagnostics);
    if (sameFile(output, document.source_path))
        throw Error("input and output must be different files");
    checkCancelled(callbacks);
    if (directPassthrough(document, options))
        return exportPassthrough(document, options, export_options, output, callbacks);
    const auto &fits = document.pages;
    const bool dual = fits.size() == 2;
    const auto reported = [&](const fs::path &path) {
        return (published.empty() ? path : published / path.filename()).u8string();
    };
    std::vector<std::optional<Canvas>> plans(enabled_pages.size());
    std::vector<std::exception_ptr> plan_failures(enabled_pages.size());
    {
        std::mutex callback_mutex;
        const auto shared = serializedCallbacks(callbacks, callback_mutex);
        parallelTasks(static_cast<int>(enabled_pages.size()), [&](int k) {
            const auto index = static_cast<std::size_t>(k);
            const auto i = enabled_pages[index];
            try {
                plans[index] = planCanvas(document, i, render_options[i], shared);
            } catch (...) {
                plan_failures[index] = std::current_exception();
            }
        });
    }
    std::vector<fs::path> outputs;
    std::vector<Canvas> canvases;
    std::vector<PageProjection> projections;
    for (std::size_t k = 0; k < enabled_pages.size(); ++k) {
        const auto i = enabled_pages[k];
        const auto path = detail::pageOutputPath(export_options.output, dual, i);
        if (sameFile(path, export_options.input))
            throw Error("input and output must be different files");
        outputs.push_back(path);
        if (plan_failures[k])
            std::rethrow_exception(plan_failures[k]);
        canvases.push_back(std::move(*plans[k]));
        reportWarnings(canvases.back(), callbacks);
        projections.push_back(*preparedProjection(document, i));
        if (!canvases.back().crop.is_null())
            projections.back().diagnostics["paper_crop"] = canvases.back().crop;
    }
    for (const auto &canvas : canvases)
        if (canvas.size.width > maximum_export_side || canvas.size.height > maximum_export_side)
            throw ExportTooLarge();
    json pages = json::array();
    std::vector<ExportedPage> result;
    for (std::size_t output_index = 0; output_index < enabled_pages.size(); ++output_index) {
        const auto i = enabled_pages[output_index];
        const auto &fit = fits[i];
        auto page_options = combinedOptions(document, render_options[i], output, diagnostics);
        static_cast<AnalysisOptions &>(page_options) = analysis_options[i];
        auto &projection = projections[output_index];
        const auto &canvas = canvases[output_index];
        const char *side = dual ? (i ? "right" : "left") : "single";
        if (!projection.diagnostics.contains("content_assessment"))
            projection.diagnostics["content_assessment"] = document.assessment;
        projection.diagnostics["requested_modes"] = {
            {"pages", page_options.page_count ? json(*page_options.page_count) : json(nullptr)},
            {"music", page_options.music ? json(*page_options.music) : json(nullptr)},
            {"crinkled", page_options.crinkled ? json(*page_options.crinkled) : json(nullptr)},
            {"correction", correctionName(page_options.correction)}};
        const bool cropped = !canvas.crop.is_null();
        projection.diagnostics["output_kind"] =
            page_options.diagnostic ? (cropped ? "annotated_dewarped" : "annotated_source")
                                    : "dewarped";
        progress(callbacks, renderingProgress(dual ? (i ? 2 : 1) : 0, cropped));
        const auto rendered = writePageImage(document, fit, projection, canvas, page_options,
                                             outputs[output_index], callbacks, i, staged);
        if (!rendered.background.is_null())
            projection.diagnostics["crop_background"] = rendered.background;
        if (!page_options.diagnostics.empty()) {
            const auto folder =
                dual ? page_options.diagnostics / (i ? "b" : "a") : page_options.diagnostics;
            const auto report_path = saveDiagnostics(
                folder, document.source_path, grayPixels(document), fit.staves, projection, canvas,
                rendered.preview, fit.evidence, sourceSize(document), document.analysis_scale,
                page_options.diagnostic, rendered.detail_preview);
            if (page_options.diagnostic) {
                auto report = json::parse(std::ifstream(report_path));
                report["diagnostic_image"]["size"] = {rendered.size.width, rendered.size.height};
                if (cropped)
                    report["diagnostic_image"]["coordinate_space"] = "cropped dewarped page";
                writeFileWhole(report_path, report.dump(2) + "\n");
            }
        }
        pages.push_back({{"side", side},
                         {"diagnostics", dual ? (i ? "b" : "a") : "."},
                         {"output", reported(outputs[output_index])}});
        result.push_back({outputs[output_index], side, rendered.size, {}, canvas.warnings});
    }
    if (dual && !export_options.diagnostics.empty()) {
        json paths = json::array();
        for (const auto &path : outputs)
            paths.push_back(reported(path));
        const json report = {{"page_count", 2},
                             {"mode", "two-page"},
                             {"outputs", paths},
                             {"pages", pages},
                             {"each_output_preserves_entire_source",
                              std::all_of(canvases.begin(), canvases.end(), [](const auto &canvas) {
                                  return canvas.crop.is_null();
                              })}};
        writeDiagnosticText(export_options.diagnostics, document.source_path, "report.json",
                            report.dump(2) + "\n");
    }
    return result;
}
} // namespace

std::vector<ExportedPage> exportDocument(const Document &document,
                                         const std::filesystem::path &output,
                                         const RenderOptions &options,
                                         const std::filesystem::path &diagnostics,
                                         const PipelineCallbacks &callbacks) {
    return exportPages(document, output, std::vector<RenderOptions>(document.pages.size(), options),
                       std::vector<AnalysisOptions>(document.pages.size(), document.options),
                       diagnostics, callbacks);
}

namespace {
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
