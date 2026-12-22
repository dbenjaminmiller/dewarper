#include "dewarper/layer_separation.hpp"
#include "dewarper/image_io.hpp"
#include "dewarper/page_folds.hpp"
#include "dewarper/paper_detection.hpp"
#include "dewarper/staff_redraw.hpp"
#include "connected_components.hpp"
#include "fold_bounds.hpp"
#include "gpu_analysis.hpp"
#include "page_boundary.hpp"
#include "pipeline_internal.hpp"
#include "statistics.hpp"
#include "layer_marks.hpp"
#include "layer_sides.hpp"
#include "page_support.hpp"
#include "parallel.hpp"
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <vector>
#include <utility>

namespace dewarper {
namespace {
using json = nlohmann::json;

using detail::clampedRankQuantileOrNaN;
using detail::FineSurface;
using detail::FlatRect;
using detail::SideEdge;

class SideSampler {
  public:
    SideSampler(const std::vector<cv::Point2d> &image, int rows, int columns, double scale)
        : map_x_(rows, columns, CV_32F), map_y_(rows, columns, CV_32F) {
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < columns; ++j) {
                const auto &point = image[std::size_t(i) * columns + j];
                const bool valid = detail::finite(point);
                map_x_.at<float>(i, j) = valid ? float(point.x * scale) : -1e6f;
                map_y_.at<float>(i, j) = valid ? float(point.y * scale) : -1e6f;
            }
    }
    cv::Mat operator()(const cv::Mat &feature, float outside) const {
        cv::Mat out;
        cv::remap(feature, out, map_x_, map_y_, cv::INTER_LINEAR, cv::BORDER_CONSTANT, outside);
        return out;
    }

  private:
    cv::Mat map_x_, map_y_;
};

double windowMean(const cv::Mat &feature, int i, int from, int to, int last) {
    double sum = 0.;
    int count = 0;
    for (int k = std::max(0, from); k <= std::min(last, to); ++k) {
        sum += feature.at<float>(i, k);
        ++count;
    }
    return count ? sum / count : 0.;
}

void keepStrongest(cv::Mat &map, int i, int last, int spread, int from) {
    std::vector<float> row(map.cols, 0.f);
    for (int j = 0; j <= last; ++j) {
        float value = map.at<float>(i, j);
        for (int k = std::max(0, j - spread); k <= std::min(last, j + spread); ++k)
            if (map.at<float>(i, k) > value || (k < j && map.at<float>(i, k) == value))
                value = 0.f;
        row[j] = value;
    }
    for (int j = 0; j < map.cols; ++j)
        map.at<float>(i, j) = j < from ? 0.f : row[j];
}

double colourLikeness(double chroma) { return std::exp(-std::pow(chroma / 25., 2.)); }
double brightnessLikeness(double ratio) { return std::clamp((ratio - .15) / .25, 0., 1.); }

struct StraightLine {
    double a = 0., b = 0.;
};
StraightLine fitStraightLine(const std::vector<int> &rows, const std::vector<double> &along,
                             const std::vector<double> &across, double least_spread) {
    std::vector<std::uint8_t> used(along.size(), 0);
    for (const int i : rows)
        used[i] = 1;
    double a = 0., b = 0.;
    for (int round = 0; round < 4; ++round) {
        double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (const int i : rows)
            if (used[i]) {
                const double x = along[i], y = across[i];
                n += 1;
                sx += x;
                sy += y;
                sxx += x * x;
                sxy += x * y;
            }
        const double variance = sxx - sx * sx / std::max(n, 1.);
        b = n >= 2 && variance > 0 ? (sxy - sx * sy / n) / variance : 0.;
        a = (sy - b * sx) / std::max(n, 1.);
        std::vector<double> residuals;
        for (const int i : rows)
            residuals.push_back(std::abs(across[i] - (a + b * along[i])));
        const double spread =
            std::max(least_spread, 1.4826 * clampedRankQuantileOrNaN(residuals, .5));
        for (const int i : rows)
            used[i] = std::abs(across[i] - (a + b * along[i])) < 2.5 * spread;
    }
    return {a, b};
}
} // namespace

namespace detail {
SideEdge findSide(int side, const FlatRect &core, const PageModel &model, const Surface &surface,
                  const cv::Mat &blocked, const cv::Mat &other_paper, const cv::Mat &discount,
                  json &diagnostics, std::optional<std::pair<double, double>> span) {
    constexpr int kRows = 120, kColumns = 320;
    const bool vertical = side < 2;
    const double along_size = vertical ? core.height() : core.width();
    const double across_size = vertical ? core.width() : core.height();
    const double extension = along_size * .5, inward = across_size * .04;
    double reach = std::max(across_size, along_size) * 2.;
    {
        const cv::Size analysis(cvRound(surface.luminance.cols / surface.scale),
                                cvRound(surface.luminance.rows / surface.scale));
        const double w = analysis.width - 1., h = analysis.height - 1.;
        double low = std::numeric_limits<double>::infinity(), high = -low;
        for (const auto &flat_corner : model.inverse({{0., 0.},
                                                      {w, 0.},
                                                      {w, h},
                                                      {0., h},
                                                      {w / 2, 0.},
                                                      {w / 2, h},
                                                      {0., h / 2},
                                                      {w, h / 2}})) {
            if (!detail::finite(flat_corner))
                continue;
            const double across = vertical ? flat_corner.x : flat_corner.y;
            low = std::min(low, across);
            high = std::max(high, across);
        }
        if (std::isfinite(low) && std::isfinite(high) && high > low)
            reach = std::max(reach, high - low);
    }
    const double step = (reach + inward) / kColumns;
    const double outward = side == 0 || side == 2 ? -1. : 1.;
    const double edge = side == 0 ? core.x0 : side == 1 ? core.x1 : side == 2 ? core.y0 : core.y1;
    const double start = edge - outward * inward;
    const double along0 = span ? span->first : (vertical ? core.y0 : core.x0) - extension;
    const double along_step =
        (span ? span->second - span->first : along_size + 2 * extension) / (kRows - 1);
    std::vector<cv::Point2d> flat;
    flat.reserve(kRows * kColumns);
    for (int i = 0; i < kRows; ++i)
        for (int j = 0; j < kColumns; ++j) {
            const double a = along0 + i * along_step, c = start + outward * j * step;
            flat.emplace_back(vertical ? c : a, vertical ? a : c);
        }
    const SideSampler sample(model.forward(flat), kRows, kColumns, surface.scale);
    const cv::Mat Y = sample(surface.luminance, -1.f), R = sample(surface.red, 0.f),
                  G = sample(surface.green, 0.f), T = sample(surface.texture, 0.f);
    const cv::Mat B = sample(blocked, 0.f), M = sample(discount, 0.f),
                  Raw = sample(surface.raw, -1.f);
    cv::Mat Seen(kRows, kColumns, CV_32F);
    for (int i = 0; i < kRows; ++i)
        for (int j = 0; j < kColumns; ++j) {
            const float print = std::clamp(4.f * M.at<float>(i, j), 0.f, 1.f);
            const float level = Y.at<float>(i, j), raw = Raw.at<float>(i, j);
            Seen.at<float>(i, j) =
                level < 0 || raw < 0 ? -1.f : level * print + raw * (1.f - print);
        }
    const cv::Mat O = sample(other_paper, 0.f);
    const int first_edge_column = static_cast<int>((inward + across_size * .015) / step);

    const int reference_columns = std::max(3, static_cast<int>(inward / step));
    std::vector<double> y_ref(kRows), r_ref(kRows), g_ref(kRows), t_ref(kRows);
    for (int i = 0; i < kRows; ++i) {
        std::vector<double> ys, rs, gs, ts;
        for (int di = -6; di <= 6; ++di) {
            const int row = std::clamp(i + di, 0, kRows - 1);
            for (int j = 0; j < reference_columns; ++j)
                if (Y.at<float>(row, j) >= 0) {
                    ys.push_back(Y.at<float>(row, j));
                    rs.push_back(R.at<float>(row, j));
                    gs.push_back(G.at<float>(row, j));
                    ts.push_back(T.at<float>(row, j));
                }
        }
        y_ref[i] = ys.empty() ? 200. : std::max(20., clampedRankQuantileOrNaN(ys, .5));
        r_ref[i] = rs.empty() ? 1. / 3 : clampedRankQuantileOrNaN(rs, .5);
        g_ref[i] = gs.empty() ? 1. / 3 : clampedRankQuantileOrNaN(gs, .5);
        t_ref[i] = ts.empty() ? 2. : clampedRankQuantileOrNaN(ts, .5);
    }

    constexpr int kWindow = 3;
    cv::Mat paper(kRows, kColumns, CV_32F), evidence(kRows, kColumns, CV_32F);
    cv::Mat bonus = cv::Mat::zeros(kRows, kColumns, CV_32F);
    std::vector<int> last_valid(kRows, kColumns - 1);
    std::vector<std::uint8_t> meets_page(kRows, 0);
    std::vector<std::vector<std::pair<int, int>>> object_rows(kRows);
    for (int i = 0; i < kRows; ++i) {
        for (int j = 0; j < kColumns; ++j)
            if (Y.at<float>(i, j) < 0 || B.at<float>(i, j) > .5f) {
                last_valid[i] = j - 1;
                meets_page[i] = Y.at<float>(i, j) >= 0 && O.at<float>(i, j) <= .5f;
                break;
            }
        double r_paper = r_ref[i], g_paper = g_ref[i];
        for (int j = 0; j < kColumns; ++j) {
            const double y = Y.at<float>(i, j);
            if (y < 0) {
                paper.at<float>(i, j) = 0.f;
                continue;
            }
            const double r = R.at<float>(i, j), g = G.at<float>(i, j);
            const double chroma = std::hypot(r - r_paper, g - g_paper) * 1000.;
            const double colour = colourLikeness(chroma);
            const double seen = std::max(0.f, Seen.at<float>(i, j));
            const double brightness = brightnessLikeness(std::min(y, seen) / y_ref[i]);
            const double texture = std::exp(-std::max(0., T.at<float>(i, j) - t_ref[i] - 1.5) / 3.);
            const double likeness = colour * brightness * texture;
            paper.at<float>(i, j) = static_cast<float>(likeness);
            if (chroma < 10. && brightness * texture > .5) {
                r_paper += (r - r_paper) * .25;
                g_paper += (g - g_paper) * .25;
            }
        }
        {
            const int narrowest = std::max(6, static_cast<int>(.02 * across_size / step)),
                      widest = static_cast<int>(.4 * across_size / step),
                      resume = std::max(8, static_cast<int>(.1 * across_size / step));
            int j = first_edge_column;
            while (j <= last_valid[i]) {
                if (paper.at<float>(i, j) >= .5f) {
                    ++j;
                    continue;
                }
                int end = j;
                double likeness = 0.;
                while (end <= last_valid[i] && paper.at<float>(i, end) < .5f) {
                    likeness += paper.at<float>(i, end);
                    ++end;
                }
                const int width = end - j;
                int paper_beyond = 0;
                while (end + paper_beyond <= last_valid[i] &&
                       paper.at<float>(i, end + paper_beyond) >= .6f)
                    ++paper_beyond;
                const bool paper_before =
                    j >= 4 && paper.at<float>(i, j - 1) >= .5f && paper.at<float>(i, j - 2) >= .5f;
                if (paper_before && width >= narrowest && width <= widest &&
                    likeness / width < .3 && paper_beyond >= std::max(resume, 2 * width)) {
                    for (int k = j; k < end; ++k)
                        paper.at<float>(i, k) = 1.f;
                    object_rows[i].emplace_back(std::max(0, j - kWindow),
                                                std::min(last_valid[i], end + kWindow));
                }
                j = end;
            }
        }
        for (int j = 0; j < kColumns; ++j) {
            double value = 0.;
            if (j + 1 <= last_valid[i]) {
                const auto mean = [&](const cv::Mat &feature, int from, int to) {
                    return windowMean(feature, i, from, to, last_valid[i]);
                };
                const double inner = mean(Y, j - kWindow + 1, j),
                             outer = mean(Y, j + 1, j + kWindow);
                const double step_contrast =
                    std::max(std::abs(inner - outer), std::abs(mean(Seen, j - kWindow + 1, j) -
                                                               mean(Seen, j + 1, j + kWindow))) /
                    y_ref[i] / .12;
                double inner_max = 0., outer_max = 0.;
                for (int k = std::max(0, j - kWindow); k < j; ++k)
                    inner_max = std::max(inner_max, double(Y.at<float>(i, k)));
                for (int k = j + 1; k <= std::min(last_valid[i], j + kWindow); ++k)
                    outer_max = std::max(outer_max, double(Y.at<float>(i, k)));
                double valley = std::max(0., std::min(inner_max, outer_max) - Y.at<float>(i, j)) /
                                y_ref[i] / .06;
                for (const int width : {8, 20}) {
                    double before = 0., after = 0.;
                    for (int k = std::max(0, j - width); k < j; ++k)
                        before = std::max(before, double(Y.at<float>(i, k)));
                    for (int k = j + 1; k <= std::min(last_valid[i], j + width); ++k)
                        after = std::max(after, double(Y.at<float>(i, k)));
                    if (j + width <= last_valid[i] && j >= width)
                        valley = std::max(
                            valley, std::max(0., std::min(before, after) - Y.at<float>(i, j)) /
                                        y_ref[i] / .10);
                }
                double raw_inner = 0., raw_outer = 0.;
                for (int k = std::max(0, j - kWindow); k < j; ++k)
                    raw_inner = std::max(raw_inner, double(Raw.at<float>(i, k)));
                for (int k = j + 1; k <= std::min(last_valid[i], j + kWindow); ++k)
                    raw_outer = std::max(raw_outer, double(Raw.at<float>(i, k)));
                const double line =
                    std::max(0., std::min(raw_inner, raw_outer) - Raw.at<float>(i, j)) / y_ref[i] /
                    .08;
                const double chroma_step =
                    std::hypot(mean(R, j + 1, j + kWindow) - mean(R, j - kWindow + 1, j),
                               mean(G, j + 1, j + kWindow) - mean(G, j - kWindow + 1, j)) *
                    1000. / 15.;
                const double texture_step =
                    (mean(T, j + 1, j + kWindow) - mean(T, j - kWindow + 1, j)) / 4.;
                value = std::max({step_contrast, valley, line, chroma_step, texture_step});
                value = std::min(4., std::max(0., value - .5));
                value *= std::clamp(1. - 3. * M.at<float>(i, j), 0., 1.);
                if (j < first_edge_column)
                    value = 0.;
                for (const auto &[from, to] : object_rows[i])
                    if (j >= from && j <= to)
                        value *= .2;
            }
            evidence.at<float>(i, j) = static_cast<float>(value);
        }
        keepStrongest(evidence, i, kColumns - 1, 2, 0);
        if (last_valid[i] >= 0) {
            const int end =
                meets_page[i] ? std::max(first_edge_column, (first_edge_column + last_valid[i]) / 2)
                              : last_valid[i];
            bonus.at<float>(i, end) = meets_page[i] ? .5f : 1.5f;
        }
    }

    constexpr double kNotPaper = .12, kCrossing = 1., kDistance = .0005, kMostObjection = 2.;
    std::vector<std::vector<float>> costs(kRows, std::vector<float>(kColumns, 0.f));
    for (int i = 0; i < kRows; ++i) {
        auto &out = costs[i];
        if (last_valid[i] < 0)
            continue;
        double crossed = 0., passed = 0.;
        for (int j = 0; j <= last_valid[i]; ++j) {
            crossed += 1. - paper.at<float>(i, j);
            out[j] = static_cast<float>(-evidence.at<float>(i, j) - bonus.at<float>(i, j) +
                                        kNotPaper * crossed + kCrossing * passed + kDistance * j);
            passed += evidence.at<float>(i, j);
        }
        for (int j = last_valid[i] + 1; j < kColumns; ++j)
            out[j] = out[last_valid[i]];
        const float best = *std::min_element(out.begin(), out.begin() + last_valid[i] + 1);
        for (auto &value : out)
            value = std::min(value - best, static_cast<float>(kMostObjection));
    }
    constexpr int kSlopes = 41;
    const double most_slope = std::tan(8. * CV_PI / 180.) * along_step / step;
    const double middle_row = (kRows - 1) / 2.;
    double best_cost = std::numeric_limits<double>::infinity(), best_column = 0., best_slope = 0.;
    for (int k = 0; k < kSlopes; ++k) {
        const double slope = most_slope * (2. * k / (kSlopes - 1) - 1.);
        for (int column = 0; column < kColumns; ++column) {
            double total = 0.;
            for (int i = 0; i < kRows && total < best_cost; ++i) {
                const int j =
                    std::clamp(static_cast<int>(std::lround(column + slope * (i - middle_row))), 0,
                               kColumns - 1);
                total += costs[i][j];
            }
            if (total < best_cost) {
                best_cost = total;
                best_column = column;
                best_slope = slope;
            }
        }
    }
    SideEdge result;
    result.side = side;
    result.step = step;
    std::vector<int> path(kRows);
    for (int i = 0; i < kRows; ++i) {
        const int j = static_cast<int>(std::lround(best_column + best_slope * (i - middle_row)));
        path[i] = std::clamp(j, 0, last_valid[i] >= 0 ? last_valid[i] : kColumns - 1);
    }
    double evidence_sum = 0.;
    int frame_rows = 0;
    for (int i = 0; i < kRows; ++i) {
        result.along.push_back(along0 + i * along_step);
        result.across.push_back(start + outward * (path[i] + .5) * step);
        frame_rows += path[i] == last_valid[i];
        evidence_sum += evidence.at<float>(i, path[i]);
    }
    int object_samples = 0;
    for (const auto &row : object_rows)
        for (const auto &[from, to] : row)
            object_samples += to - from + 1;
    diagnostics["sides"][kSideNames[side]] = {{"mean_evidence", evidence_sum / kRows},
                                              {"frame_fraction", double(frame_rows) / kRows},
                                              {"core_edge", edge},
                                              {"object_samples", object_samples}};
    return result;
}

FineSurface fineSurface(const cv::Mat &bgr, const cv::Mat &gray, const cv::Mat &marks) {
    FineSurface fine;
    gray.convertTo(fine.luminance, CV_32F);
    detail::gaussianBlur(fine.luminance, fine.luminance, {0, 0}, 1.);
    {
        cv::Mat colour;
        bgr.convertTo(colour, CV_32FC3);
        detail::gaussianBlur(colour, colour, {0, 0}, 2.);
        fine.red.create(bgr.size(), CV_32F);
        fine.green.create(bgr.size(), CV_32F);
        detail::parallelChunks(bgr.rows, 32, [&](int begin, int end) {
            for (int y = begin; y < end; ++y) {
                const auto *c = colour.ptr<cv::Vec3f>(y);
                auto *r = fine.red.ptr<float>(y);
                auto *g = fine.green.ptr<float>(y);
                for (int x = 0; x < bgr.cols; ++x) {
                    const float inv = 1.f / (c[x][0] + c[x][1] + c[x][2] + 1.f);
                    r[x] = c[x][2] * inv;
                    g[x] = c[x][1] * inv;
                }
            }
        });
    }
    cv::Mat print = printLikeMarks(marks);
    detail::dilate(print, print, cv::getStructuringElement(cv::MORPH_ELLIPSE, {17, 17}));
    print.convertTo(fine.marks, CV_32F, 1. / 255);
    return fine;
}
} // namespace detail

namespace {
struct SideBand {
    static constexpr int kRows = 240;
    int side = 0;
    bool vertical = false;
    double outward = 1.;
    double pixel = 0.;
    double across_size = 0.;
    double along0 = 0., along_step = 0., start = 0., step = 0.;
    int columns = 0;
    cv::Mat Y, R, G, M, C, I, B, P;
    std::vector<int> first_valid, last_valid, first_near;
    std::vector<std::uint8_t> meets_frame;
    std::vector<int> rows;
    std::vector<double> y_ref, r_ref, g_ref;
    int line_window = 2;
    cv::Mat paper, evidence, straight;
};

std::optional<SideBand> sideBand(const SideEdge &coarse, const FlatRect &observed,
                                 const PageModel &model, const FineSurface &fine,
                                 const cv::Mat &blocked) {
    constexpr int kRows = SideBand::kRows;
    const int side = coarse.side;
    const bool vertical = side < 2;
    const double outward = side == 0 || side == 2 ? -1. : 1.;
    const auto flatPoint = [&](double along, double across) {
        return vertical ? cv::Point2d(across, along) : cv::Point2d(along, across);
    };
    const double middle = .5 * (coarse.along.front() + coarse.along.back());
    const double probe = 1e-3;
    const auto probes = model.forward(
        {flatPoint(middle, coarse.at(middle)), flatPoint(middle, coarse.at(middle) + probe)});
    if (!detail::finite(probes[0]) || !detail::finite(probes[1]))
        return std::nullopt;
    const double pixel = probe / std::max(1e-9, cv::norm(probes[1] - probes[0]));
    const double observed_edge = side == 0   ? observed.x0
                                 : side == 1 ? observed.x1
                                 : side == 2 ? observed.y0
                                             : observed.y1;
    const double across_size = vertical ? observed.width() : observed.height();
    const double core_limit = observed_edge + outward * .01 * across_size;
    const auto inner = [&](double along) {
        const double edge = coarse.at(along);
        return outward * (edge - core_limit) > 0 ? core_limit : edge;
    };
    const auto near_coarse = [&](double along) {
        const double inside = coarse.at(along) - outward * 6 * coarse.step;
        return outward * (inside - core_limit) > 0 ? inside : core_limit;
    };
    double start = inner(coarse.along.front());
    for (const double along : coarse.along)
        if (outward * (inner(along) - start) < 0)
            start = inner(along);
    double reach = 0.;
    for (const double edge : coarse.across)
        reach = std::max(reach, outward * (edge - start));
    const double beyond = 2 * coarse.step + .03 * across_size;
    reach += beyond;
    if (!(reach > 20 * pixel))
        return std::nullopt;
    constexpr int kMostColumns = 2400;
    const int columns = std::min(kMostColumns, static_cast<int>(reach / pixel) + 1);
    const double step = reach / (columns - 1);
    const double along0 = coarse.along.front(),
                 along_step = (coarse.along.back() - coarse.along.front()) / (kRows - 1);
    std::vector<cv::Point2d> flat;
    flat.reserve(std::size_t(kRows) * columns);
    for (int i = 0; i < kRows; ++i)
        for (int j = 0; j < columns; ++j)
            flat.push_back(flatPoint(along0 + i * along_step, start + outward * j * step));
    SideBand band;
    band.side = side;
    band.vertical = vertical;
    band.outward = outward;
    band.pixel = pixel;
    band.across_size = across_size;
    band.along0 = along0;
    band.along_step = along_step;
    band.start = start;
    band.step = step;
    band.columns = columns;
    const SideSampler sample(model.forward(flat), kRows, columns, 1.);
    band.Y = sample(fine.luminance, -1.f);
    band.R = sample(fine.red, 0.f);
    band.G = sample(fine.green, 0.f);
    band.M = sample(fine.marks, 0.f);
    band.C = sample(fine.content, 0.f);
    band.I = sample(fine.ink, 0.f);
    band.B = sample(blocked, 0.f);
    if (!fine.paper.empty())
        band.P = sample(fine.paper, 0.f);
    const cv::Mat &Y = band.Y, &C = band.C, &B = band.B;

    auto &first_valid = band.first_valid, &last_valid = band.last_valid,
         &first_near = band.first_near;
    first_valid.resize(kRows);
    last_valid.resize(kRows);
    first_near.resize(kRows);
    auto &meets_frame = band.meets_frame;
    meets_frame.assign(kRows, 0);
    for (int i = 0; i < kRows; ++i) {
        const double along = along0 + i * along_step;
        first_valid[i] =
            std::clamp(static_cast<int>(outward * (inner(along) - start) / step), 0, columns - 1);
        const double limit = outward * (coarse.at(along) - start) + beyond;
        last_valid[i] = std::clamp(static_cast<int>(limit / step), 0, columns - 1);
        for (int j = 0; j <= last_valid[i]; ++j)
            if (Y.at<float>(i, j) < 0 || B.at<float>(i, j) > .5f) {
                last_valid[i] = j - 1;
                meets_frame[i] = Y.at<float>(i, j) < 0;
                break;
            }
        const int clearance = static_cast<int>(std::ceil(8 * pixel / step));
        for (int j = last_valid[i]; j >= first_valid[i]; --j)
            if (C.at<float>(i, j) > .5f) {
                first_valid[i] = std::min(last_valid[i], j + clearance);
                break;
            }
        first_near[i] =
            std::max(first_valid[i],
                     std::clamp(static_cast<int>(outward * (near_coarse(along) - start) / step), 0,
                                columns - 1));
    }
    for (int i = 0; i < kRows; ++i)
        if (last_valid[i] >= 0 && first_valid[i] <= last_valid[i])
            band.rows.push_back(i);
    return band;
}

void measureEdgeEvidence(SideBand &band) {
    constexpr int kRows = SideBand::kRows;
    const int columns = band.columns;
    const double pixel = band.pixel, step = band.step;
    const cv::Mat &Y = band.Y, &R = band.R, &G = band.G, &M = band.M, &I = band.I, &B = band.B;
    const auto &first_valid = band.first_valid, &last_valid = band.last_valid;
    const auto &meets_frame = band.meets_frame;
    const int reference = std::min(columns, std::max(8, static_cast<int>(20 * pixel / step)));
    auto &y_ref = band.y_ref, &r_ref = band.r_ref, &g_ref = band.g_ref;
    y_ref.resize(kRows);
    r_ref.resize(kRows);
    g_ref.resize(kRows);
    for (int i = 0; i < kRows; ++i) {
        std::vector<double> ys, rs, gs;
        for (int di = -4; di <= 4; ++di) {
            const int row = std::clamp(i + di, 0, kRows - 1);
            for (int j = first_valid[row];
                 j < std::min(first_valid[row] + reference, last_valid[row] + 1); ++j) {
                ys.push_back(Y.at<float>(row, j));
                rs.push_back(R.at<float>(row, j));
                gs.push_back(G.at<float>(row, j));
            }
        }
        y_ref[i] = ys.empty() ? 200. : std::max(20., clampedRankQuantileOrNaN(ys, .7));
        r_ref[i] = rs.empty() ? 1. / 3 : clampedRankQuantileOrNaN(rs, .5);
        g_ref[i] = gs.empty() ? 1. / 3 : clampedRankQuantileOrNaN(gs, .5);
    }
    const int line_window = band.line_window =
        std::max(2, static_cast<int>(std::lround(3 * pixel / step)));
    const int step_window = std::max(3, static_cast<int>(std::lround(5 * pixel / step)));
    auto &paper = band.paper, &evidence = band.evidence, &straight = band.straight;
    paper = cv::Mat(kRows, columns, CV_32F, cv::Scalar(0));
    evidence = cv::Mat(kRows, columns, CV_32F, cv::Scalar(0));
    straight = cv::Mat(kRows, columns, CV_32F, cv::Scalar(0));
    for (int i = 0; i < kRows; ++i) {
        const int last = last_valid[i];
        if (last < 0)
            continue;
        const auto mean = [&](const cv::Mat &feature, int from, int to) {
            return windowMean(feature, i, from, to, last);
        };
        for (int j = 0; j <= last; ++j) {
            const double y = Y.at<float>(i, j);
            const double chroma =
                std::hypot(R.at<float>(i, j) - r_ref[i], G.at<float>(i, j) - g_ref[i]) * 1000.;
            paper.at<float>(i, j) =
                static_cast<float>(colourLikeness(chroma) * brightnessLikeness(y / y_ref[i]));
            double inner_max = 0., outer_max = 0.;
            for (int k = std::max(0, j - line_window); k < j; ++k)
                inner_max = std::max(inner_max, double(Y.at<float>(i, k)));
            for (int k = j + 1; k <= std::min(last, j + line_window); ++k)
                outer_max = std::max(outer_max, double(Y.at<float>(i, k)));
            const double line = std::max(0., std::min(inner_max, outer_max) - y) / y_ref[i] / .08;
            const double brightness_step =
                std::abs(mean(Y, j - step_window + 1, j) - mean(Y, j + 1, j + step_window)) /
                y_ref[i] / .10;
            const double colour_step =
                std::hypot(mean(R, j + 1, j + step_window) - mean(R, j - step_window + 1, j),
                           mean(G, j + 1, j + step_window) - mean(G, j - step_window + 1, j)) *
                1000. / 25.;
            double value = std::max({line, brightness_step, colour_step});
            value = std::min(4., std::max(0., value - .5));
            straight.at<float>(i, j) =
                static_cast<float>(value * std::clamp(1. - 3. * I.at<float>(i, j), 0., 1.));
            value *= std::clamp(1. - 3. * M.at<float>(i, j), 0., 1.);
            evidence.at<float>(i, j) = static_cast<float>(value);
        }
    }
    cv::blur(evidence, evidence, {1, 7});
    cv::blur(straight, straight, {1, 7});
    const int spread = std::max(2, line_window);
    for (int i = 0; i < kRows; ++i) {
        const int last = last_valid[i];
        if (last < 0)
            continue;
        keepStrongest(evidence, i, last, spread, first_valid[i]);
        keepStrongest(straight, i, last, spread, 0);
        if (meets_frame[i] || (last + 1 < columns && B.at<float>(i, last + 1) > .5f))
            evidence.at<float>(i, last) = std::max(evidence.at<float>(i, last), 1.5f);
    }
}

std::vector<int> firstEdge(const SideBand &band, const std::vector<int> &first) {
    constexpr int kRows = SideBand::kRows;
    const int columns = band.columns;
    const double pixel = band.pixel, step = band.step;
    const auto &last_valid = band.last_valid;
    const cv::Mat &paper = band.paper, &evidence = band.evidence;
    constexpr double kCrossing = 1.5, kNotPaper = .02, kDistance = .0002;
    const double bend = .15 * step / pixel;
    const int reach_rows = std::max(1, static_cast<int>(60 * pixel / step));
    const double forbidden = std::numeric_limits<double>::infinity();
    std::vector<double> cost(columns), next(columns), unary(columns);
    std::vector<std::vector<int>> from(kRows, std::vector<int>(columns, -1));
    const auto unaryRow = [&](int i) {
        if (last_valid[i] < 0 || first[i] > last_valid[i]) {
            std::fill(unary.begin(), unary.end(), 0.);
            return;
        }
        double crossed = 0., passed = 0.;
        for (int j = 0; j < columns; ++j) {
            if (j > last_valid[i] || j < first[i]) {
                unary[j] = forbidden;
                continue;
            }
            crossed += 1. - paper.at<float>(i, j);
            unary[j] = -evidence.at<float>(i, j) + kNotPaper * crossed * (step / pixel) +
                       kCrossing * passed + kDistance * (j - first[i]) * (step / pixel);
            passed += evidence.at<float>(i, j);
        }
    };
    unaryRow(0);
    cost = unary;
    const bool fast_l1 = bend * reach_rows >= 4.;
    std::vector<double> fwd_val(columns), bwd_val(columns);
    std::vector<int> fwd_idx(columns), bwd_idx(columns);
    for (int i = 1; i < kRows; ++i) {
        unaryRow(i);
        const int best =
            static_cast<int>(std::min_element(cost.begin(), cost.end()) - cost.begin());
        const double best_jump = std::isfinite(cost[best]) ? cost[best] + 4. : forbidden;
        if (fast_l1) {
            double run = forbidden;
            int idx = -1;
            for (int j = 0; j < columns; ++j) {
                const double stepped = std::isfinite(run) ? run + bend : forbidden;
                if (cost[j] < stepped) {
                    run = cost[j];
                    idx = j;
                } else {
                    run = stepped;
                }
                fwd_val[j] = run;
                fwd_idx[j] = idx;
            }
            run = forbidden;
            idx = -1;
            for (int j = columns - 1; j >= 0; --j) {
                const double stepped = std::isfinite(run) ? run + bend : forbidden;
                if (cost[j] <= stepped) {
                    run = cost[j];
                    idx = j;
                } else {
                    run = stepped;
                }
                bwd_val[j] = run;
                bwd_idx[j] = idx;
            }
            for (int j = 0; j < columns; ++j) {
                if (!std::isfinite(unary[j])) {
                    next[j] = forbidden;
                    continue;
                }
                double pick = fwd_val[j];
                int src = fwd_idx[j];
                if (bwd_val[j] < pick) {
                    pick = bwd_val[j];
                    src = bwd_idx[j];
                }
                if (best_jump < pick) {
                    pick = best_jump;
                    src = best;
                }
                next[j] = std::isfinite(pick) ? pick + unary[j] : forbidden;
                from[i][j] = std::isfinite(pick) ? src : -1;
            }
        } else {
            for (int j = 0; j < columns; ++j) {
                next[j] = forbidden;
                if (!std::isfinite(unary[j]))
                    continue;
                for (int k = std::max(0, j - reach_rows);
                     k <= std::min(columns - 1, j + reach_rows); ++k) {
                    if (!std::isfinite(cost[k]))
                        continue;
                    const double candidate =
                        cost[k] + std::min(bend * std::abs(j - k), 4.) + unary[j];
                    if (candidate < next[j]) {
                        next[j] = candidate;
                        from[i][j] = k;
                    }
                }
                if (std::isfinite(cost[best]) && cost[best] + 4. + unary[j] < next[j]) {
                    next[j] = cost[best] + 4. + unary[j];
                    from[i][j] = best;
                }
            }
        }
        std::swap(cost, next);
    }
    int column = static_cast<int>(std::min_element(cost.begin(), cost.end()) - cost.begin());
    std::vector<int> path(kRows);
    for (int i = kRows - 1; i >= 0; --i) {
        path[i] = std::max(0, column);
        if (i > 0)
            column = from[i][column] >= 0 ? from[i][column] : column;
    }
    return path;
}

struct StraightEdge {
    double a = 0., b = 0., support = 0.;
};
std::vector<StraightEdge> straightEdges(const SideBand &band, const std::vector<int> &page_rows) {
    constexpr int kRows = SideBand::kRows;
    const int columns = band.columns;
    const double pixel = band.pixel, step = band.step;
    const auto &rows = band.rows, &last_valid = band.last_valid;
    const cv::Mat &Y = band.Y, &R = band.R, &G = band.G, &C = band.C;
    const auto &y_ref = band.y_ref;
    std::vector<int> print_end(kRows, -1);
    for (const int i : rows)
        for (int j = std::min(last_valid[i], columns - 1); j >= 0; --j)
            if (C.at<float>(i, j) > .5f) {
                print_end[i] = j;
                break;
            }
    const double tilt = std::tan(8. * CV_PI / 180.) * band.along_step / step;
    constexpr int kTilts = 33;
    std::vector<std::vector<int>> active_cols(page_rows.size());
    for (std::size_t r = 0; r < page_rows.size(); ++r) {
        const int i = page_rows[r];
        const int last = last_valid[i];
        if (last < 0)
            continue;
        const float *srow = band.straight.ptr<float>(i);
        auto &cols = active_cols[r];
        const int start = std::max(0, print_end[i] + 1);
        for (int j = start; j <= last; ++j) {
            float best = srow[j];
            if (j > 0)
                best = std::max(best, srow[j - 1]);
            if (j < last)
                best = std::max(best, srow[j + 1]);
            if (best >= .8f)
                cols.push_back(j);
        }
    }
    std::vector<StraightEdge> candidates;
    const double middle_row = (kRows - 1) / 2.;
    const int min_counted = static_cast<int>(std::ceil(.6 * page_rows.size()));
    std::vector<int> diff_counted(columns + 1), hits(columns);
    std::vector<double> support(columns, 0.);
    for (int k = 0; k < kTilts; ++k) {
        const double b = tilt * (2. * k / (kTilts - 1) - 1.);
        std::fill(diff_counted.begin(), diff_counted.end(), 0);
        std::fill(hits.begin(), hits.end(), 0);
        for (std::size_t r = 0; r < page_rows.size(); ++r) {
            const int i = page_rows[r];
            const int last = last_valid[i];
            if (last < 0)
                continue;
            const int offset = static_cast<int>(std::lround(b * (i - middle_row)));
            const int from = std::max(0, -offset), to = std::min(columns - 1, last - offset);
            if (from <= to) {
                ++diff_counted[from];
                --diff_counted[to + 1];
            }
            for (const int j : active_cols[r]) {
                const int c = j - offset;
                if (c >= 0 && c < columns)
                    ++hits[c];
            }
        }
        int counted = 0;
        const double inv_rows = 1. / page_rows.size();
        for (int c = 0; c < columns; ++c) {
            counted += diff_counted[c];
            support[c] = counted >= min_counted ? hits[c] * inv_rows : 0.;
        }
        for (int c = 0; c < columns; ++c) {
            bool peak = support[c] >= .4;
            for (int m = std::max(0, c - 3); peak && m <= std::min(columns - 1, c + 3); ++m)
                peak = support[m] < support[c] || (support[m] == support[c] && m >= c);
            if (!peak)
                continue;
            if (!detail::sideCandidatePreservesContent(c, b, middle_row, rows, print_end))
                continue;
            std::vector<double> darkness, colour;
            const int side_gap = std::max(2, band.line_window + 1);
            for (const int i : page_rows) {
                const int j = static_cast<int>(std::lround(c + b * (i - middle_row)));
                if (j - side_gap < 0 || j + side_gap > last_valid[i])
                    continue;
                const double both =
                    std::min(Y.at<float>(i, j - side_gap), Y.at<float>(i, j + side_gap));
                darkness.push_back((both - Y.at<float>(i, j)) / y_ref[i]);
                colour.push_back(
                    std::hypot(R.at<float>(i, j) - .5 * (R.at<float>(i, j - side_gap) +
                                                         R.at<float>(i, j + side_gap)),
                               G.at<float>(i, j) - .5 * (G.at<float>(i, j - side_gap) +
                                                         G.at<float>(i, j + side_gap))) *
                    1000.);
            }
            if (!darkness.empty() && (clampedRankQuantileOrNaN(darkness, .5) > .35 ||
                                      clampedRankQuantileOrNaN(colour, .5) > 12.))
                continue;
            candidates.push_back({c - b * middle_row, b, support[c]});
        }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const auto &x, const auto &y) { return x.support > y.support; });
    std::vector<StraightEdge> lines;
    const double apart = 2. * pixel / step;
    for (const auto &candidate : candidates) {
        const double at = candidate.a + candidate.b * middle_row;
        if (std::none_of(lines.begin(), lines.end(), [&](const auto &line) {
                return std::abs(line.a + line.b * middle_row - at) < apart;
            }))
            lines.push_back(candidate);
    }
    std::sort(lines.begin(), lines.end(), [&](const auto &x, const auto &y) {
        return x.a + x.b * middle_row < y.a + y.b * middle_row;
    });
    return lines;
}

std::string firstEdgeChoice(const SideBand &band, const std::vector<int> &page_rows,
                            std::vector<int> &path, json &record) {
    constexpr int kRows = SideBand::kRows;
    const double pixel = band.pixel, step = band.step;
    const auto &rows = band.rows, &last_valid = band.last_valid;
    const cv::Mat &Y = band.Y, &R = band.R, &G = band.G, &paper = band.paper;
    const auto &y_ref = band.y_ref;
    const int line_window = band.line_window;
    std::vector<double> row_numbers(kRows);
    std::iota(row_numbers.begin(), row_numbers.end(), 0.);
    const auto near_line = fitStraightLine(
        rows, row_numbers, std::vector<double>(path.begin(), path.end()), 2. * pixel / step);
    const auto lines = straightEdges(band, page_rows);
    const double middle_row = (kRows - 1) / 2.;
    const double apart = 2. * pixel / step;
    const double near_at = near_line.a + near_line.b * middle_row;
    record["straight_edges"] = lines.size();
    if (lines.empty())
        return "coarse";
    const auto &first = lines.front();
    const double first_at = first.a + first.b * middle_row;
    const double gap = near_at - first_at;
    const double stack_reach = std::max(40. * pixel, .03 * band.across_size) / step;
    const int edges =
        static_cast<int>(std::count_if(lines.begin() + 1, lines.end(), [&](const auto &line) {
            const double at = line.a + line.b * middle_row;
            return at < near_at - apart && at - first_at <= stack_reach;
        }));
    double likeness = 0.;
    int samples = 0;
    for (const int i : page_rows) {
        const double from = first.a + first.b * i + apart, to = near_line.a + near_line.b * i;
        for (int j = std::max(0, static_cast<int>(std::ceil(from)));
             j <= std::min(last_valid[i], static_cast<int>(std::floor(to))); ++j) {
            likeness += paper.at<float>(i, j);
            ++samples;
        }
    }
    const double paper_like = samples ? likeness / samples : 1.;
    std::vector<double> steps, hues;
    const int strip = std::max(3, static_cast<int>(std::lround(6 * pixel / step)));
    for (const int i : page_rows) {
        const int j = static_cast<int>(std::lround(first.a + first.b * i));
        const int in0 = j - line_window - strip, out1 = j + line_window + strip;
        if (in0 < 0 || out1 > last_valid[i])
            continue;
        double y_in = 0., y_out = 0., r_in = 0., r_out = 0., g_in = 0., g_out = 0.;
        for (int k = 0; k < strip; ++k) {
            y_in += Y.at<float>(i, in0 + k);
            r_in += R.at<float>(i, in0 + k);
            g_in += G.at<float>(i, in0 + k);
            y_out += Y.at<float>(i, out1 - k);
            r_out += R.at<float>(i, out1 - k);
            g_out += G.at<float>(i, out1 - k);
        }
        steps.push_back(std::abs(y_in - y_out) / strip / y_ref[i]);
        hues.push_back(std::hypot(r_in - r_out, g_in - g_out) / strip * 1000.);
    }
    std::vector<double> widths;
    const int around = std::max(6, static_cast<int>(std::lround(16 * pixel / step)));
    for (const int i : page_rows) {
        const int j = static_cast<int>(std::lround(first.a + first.b * i));
        if (j - around < 0 || j + around > last_valid[i])
            continue;
        const int flank = std::max(2, around / 4);
        double inside = 0., outside = 0.;
        for (int k = 0; k < flank; ++k) {
            inside += Y.at<float>(i, j - around + k);
            outside += Y.at<float>(i, j + around - k);
        }
        inside /= flank;
        outside /= flank;
        const double change = outside - inside;
        if (std::abs(change) < .05 * y_ref[i])
            continue;
        int fifth = -1, four_fifths = -1;
        for (int k = j - around; k <= j + around; ++k) {
            const double made = (Y.at<float>(i, k) - inside) / change;
            if (fifth < 0 && made >= .2)
                fifth = k;
            if (four_fifths < 0 && made >= .8)
                four_fifths = k;
        }
        if (fifth >= 0 && four_fifths >= 0)
            widths.push_back(std::abs(four_fifths - fifth) * step / pixel);
    }
    const bool sharp =
        widths.size() >= page_rows.size() / 3 && clampedRankQuantileOrNaN(widths, .5) <= 6.;
    const bool sheet_beyond =
        sharp && first.support >= .6 && steps.size() >= page_rows.size() / 2 &&
        clampedRankQuantileOrNaN(steps, .5) >= .12 && clampedRankQuantileOrNaN(hues, .5) < 8.;
    record["first_edge"] = {
        {"gap_pixels", gap * step / pixel},
        {"support", first.support},
        {"material_observations", steps.size()},
        {"sampled_rows", page_rows.size()},
        {"edges_beyond", edges},
        {"paper_like_beyond", paper_like},
        {"step", steps.empty() ? 0. : clampedRankQuantileOrNaN(steps, .5)},
        {"hue_change", hues.empty() ? 0. : clampedRankQuantileOrNaN(hues, .5)},
        {"edge_width_pixels", widths.empty() ? -1. : clampedRankQuantileOrNaN(widths, .5)}};
    double resumed = 0.;
    int resumed_samples = 0;
    for (const int i : page_rows) {
        const double from = first.a + first.b * i + apart, to = near_line.a + near_line.b * i;
        const int last = std::min(last_valid[i], static_cast<int>(std::floor(to)));
        const int span = last - static_cast<int>(std::ceil(from));
        if (span < 8)
            continue;
        for (int j = last - std::max(2, span / 5); j <= last; ++j) {
            resumed += paper.at<float>(i, j);
            ++resumed_samples;
        }
    }
    const bool paper_resumes = resumed_samples && resumed / resumed_samples >= .6;
    record["first_edge"]["paper_resumes_before_coarse_edge"] = paper_resumes;
    const bool not_paper = samples && paper_like < .45 && sharp && !paper_resumes;
    if (!(gap > apart && (edges >= 2 || not_paper || (sheet_beyond && !paper_resumes))))
        return "coarse";
    for (int i = 0; i < kRows; ++i)
        path[i] = std::clamp(static_cast<int>(std::lround(first.a + first.b * i)), 0,
                             std::max(0, last_valid[i]));
    return edges >= 2  ? "first edge, striated beyond"
           : not_paper ? "first edge, not paper beyond"
                       : "first edge, another sheet beyond";
}

std::optional<StraightLine> materialEdge(const SideBand &band, const std::vector<int> &rows) {
    const int reach = std::max(2, cvRound(5 * band.pixel / band.step));
    std::vector<double> along(SideBand::kRows), across(SideBand::kRows);
    std::vector<int> supported;
    for (const int i : rows) {
        const auto *y = band.Y.ptr<float>(i), *r = band.R.ptr<float>(i), *g = band.G.ptr<float>(i);
        const auto hue = [&](int a, int b) { return std::hypot(r[a] - r[b], g[a] - g[b]); };
        const auto score = [&](int j) {
            const int a = j - reach, b = j + reach;
            return y[a] - y[b] + 550. * hue(a, b);
        };
        int best = -1;
        double peak = 0.;
        for (int j = band.first_valid[i] + 3 * reach; j + 4 * reach <= band.last_valid[i]; ++j) {
            const int a = j - reach, b = j + reach;
            if (y[a] < 100 || y[b] < 30 || y[a] - y[b] < 12 || hue(a, b) < .008)
                continue;
            if (y[j - 3 * reach] - y[j + 4 * reach] < 14 ||
                hue(j - 3 * reach, j + 4 * reach) < .012)
                continue;
            const double value = score(j);
            if (value > peak) {
                peak = value;
                best = j;
            }
        }
        if (best < 0)
            continue;
        const double left = score(best - 1), right = score(best + 1);
        const double shift =
            std::clamp(.5 * (right - left) / std::max(.001, 2 * peak - left - right), -.5, .5);
        along[i] = i;
        across[i] = best + shift;
        supported.push_back(i);
    }
    if (supported.size() < .65 * rows.size())
        return std::nullopt;
    const double tolerance = 3 * band.pixel / band.step;
    const auto line = fitStraightLine(supported, along, across, tolerance);
    int good = 0;
    for (const int i : rows) {
        const double at = line.a + line.b * i;
        if (at < band.first_valid[i] || at > band.last_valid[i])
            return std::nullopt;
        good += across[i] > 0 && std::abs(at - across[i]) <= 2 * tolerance;
    }
    return good >= .62 * rows.size() ? std::optional(line) : std::nullopt;
}
} // namespace

namespace detail {
SideEdge refineSide(const SideEdge &coarse, const FlatRect &observed, const PageModel &model,
                    const FineSurface &fine, const cv::Mat &blocked, bool faces_page,
                    json &diagnostics) {
    constexpr int kRows = SideBand::kRows;
    auto found = sideBand(coarse, observed, model, fine, blocked);
    if (!found)
        return coarse;
    auto &band = *found;
    measureEdgeEvidence(band);
    const int side = band.side;
    const double pixel = band.pixel, step = band.step;
    const auto &last_valid = band.last_valid;
    auto path = firstEdge(band, band.first_near);
    std::string choice = "coarse";
    std::vector<int> page_rows;
    {
        const double first_along = band.vertical ? observed.y0 : observed.x0,
                     last_along = band.vertical ? observed.y1 : observed.x1;
        for (const int i : band.rows) {
            const double along = band.along0 + i * band.along_step;
            if (along >= first_along && along <= last_along)
                page_rows.push_back(i);
        }
    }
    if (!faces_page && page_rows.size() >= 8)
        choice = firstEdgeChoice(band, page_rows, path, diagnostics["sides"][kSideNames[side]]);
    std::optional<StraightLine> material;
    if (!faces_page && !band.vertical && page_rows.size() >= 80 && choice == "coarse" &&
        diagnostics["sides"][kSideNames[side]].value("mean_evidence", 0.) < 1.5) {
        material = materialEdge(band, page_rows);
        if (material)
            choice = "paper to background";
    }
    SideEdge result;
    result.side = side;
    result.step = step;
    std::vector<double> shifts;
    for (int i = 0; i < kRows; ++i) {
        const double along = band.along0 + i * band.along_step;
        result.along.push_back(along);
        const bool at_frame = !material && path[i] == last_valid[i] && band.meets_frame[i];
        const double sample = material ? material->a + material->b * i : path[i];
        result.across.push_back(band.start +
                                band.outward * (sample * step + (at_frame ? 4 * pixel : 0.)));
        shifts.push_back(std::abs(result.across.back() - coarse.at(along)) / pixel);
    }
    if (band.rows.size() >= 8) {
        const auto fit = fitStraightLine(band.rows, result.along, result.across, 2. * pixel);
        const double bend = .005 * band.across_size;
        for (int i = 0; i < kRows; ++i) {
            const double line = fit.a + fit.b * result.along[i];
            const double beyond = band.outward * (result.across[i] - line);
            result.across[i] = line + band.outward * std::clamp(beyond, 0., bend);
        }
    }
    diagnostics["sides"][kSideNames[side]]["refined_shift_pixels"] =
        clampedRankQuantileOrNaN(shifts, .5);
    diagnostics["sides"][kSideNames[side]]["refined"] = choice;
    return result;
}
} // namespace detail

namespace {
double frameDistance(const PageModel &model, cv::Size frame, int side, double along, double from,
                     double limit) {
    const bool vertical = side < 2;
    const double outward = side == 0 || side == 2 ? -1. : 1.;
    const auto inside = [&](double distance) {
        const double across = from + outward * distance;
        const auto point =
            model.forward(vertical ? cv::Point2d(across, along) : cv::Point2d(along, across));
        return detail::finite(point) && point.x >= 0 && point.y >= 0 &&
               point.x <= frame.width - 1 && point.y <= frame.height - 1;
    };
    if (!inside(0.))
        return 0.;
    if (inside(limit))
        return limit;
    double low = 0., high = limit;
    for (int k = 0; k < 24; ++k)
        (inside(.5 * (low + high)) ? low : high) = .5 * (low + high);
    return low;
}

void widenLines(SideBand &band) {
    constexpr int kRows = SideBand::kRows;
    const double pixel = band.pixel, step = band.step;
    cv::Mat wide(kRows, band.columns, CV_32F, cv::Scalar(0));
    std::vector<int> deque(band.columns);
    std::vector<float> win_max(band.columns);
    for (int i = 0; i < kRows; ++i) {
        const int last = band.last_valid[i];
        if (last < 0)
            continue;
        const float *yrow = band.Y.ptr<float>(i);
        const float *irow = band.I.ptr<float>(i);
        float *wrow = wide.ptr<float>(i);
        const double inv_ref = 1. / band.y_ref[i];
        for (const double width : {8., 16.}) {
            const int reach = std::max(2, static_cast<int>(std::lround(width * pixel / step)));
            const int start = std::max(reach, band.first_valid[i]);
            if (start + reach > last)
                continue;
            int head = 0, tail = 0;
            for (int p = 0; p <= last; ++p) {
                const float v = yrow[p];
                while (tail > head && yrow[deque[tail - 1]] <= v)
                    --tail;
                deque[tail++] = p;
                if (deque[head] <= p - reach)
                    ++head;
                win_max[p] = yrow[deque[head]];
            }
            for (int j = start; j + reach <= last; ++j) {
                const float before = std::max(0.f, win_max[j - 1]);
                const float after = std::max(0.f, win_max[j + reach]);
                const double depth = (std::min(before, after) - yrow[j]) * inv_ref;
                const double value =
                    std::clamp(depth / .08 - .5, 0., 4.) * std::clamp(1. - 3. * irow[j], 0., 1.);
                wrow[j] = std::max(wrow[j], static_cast<float>(value));
            }
        }
    }
    cv::blur(wide, wide, {1, 7});
    const int spread = std::max(2, band.line_window);
    for (int i = 0; i < kRows; ++i)
        if (band.last_valid[i] >= 0)
            keepStrongest(wide, i, band.last_valid[i], spread, 0);
    cv::max(band.straight, wide, band.straight);
}

struct LeafCurve {
    double c = 0., b = 0., q = 0., support = 0.;
    double at(int i) const {
        constexpr double middle = (SideBand::kRows - 1) / 2.;
        const double t = (i - middle) / middle;
        return c + b * (i - middle) + q * t * t;
    }
};
std::vector<LeafCurve> leafCurves(const SideBand &band, const std::vector<int> &rows) {
    constexpr int kTilts = 33, kBows = 17;
    const int columns = band.columns;
    const double tilt = std::tan(8. * CV_PI / 180.) * band.along_step / band.step,
                 bow = std::max(4., .03 * band.across_size / band.step);
    std::vector<std::vector<int>> active_cols(rows.size());
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const int i = rows[r];
        const int last = band.last_valid[i];
        if (last < 0)
            continue;
        const float *srow = band.straight.ptr<float>(i);
        auto &cols = active_cols[r];
        int last_hit = -10;
        for (int j = 0; j <= last; ++j) {
            if (srow[j] >= .8f) {
                const int from = std::max(last_hit + 1, std::max(0, j - 2));
                const int to = std::min(last, j + 2);
                for (int p = from; p <= to; ++p)
                    cols.push_back(p);
                last_hit = to;
            }
        }
    }
    const int min_counted = static_cast<int>(std::ceil(.6 * rows.size()));
    const double inv_rows = 1. / rows.size();
    std::vector<LeafCurve> candidates;
    std::vector<double> support(columns);
    std::vector<int> hits(columns), diff_counted(columns + 1), diff_print(columns + 1);
    for (int k = 0; k < kTilts; ++k)
        for (int m = 0; m < kBows; ++m) {
            const LeafCurve shape{0., tilt * (2. * k / (kTilts - 1) - 1.),
                                  bow * (2. * m / (kBows - 1) - 1.), 0.};
            std::fill(hits.begin(), hits.end(), 0);
            std::fill(diff_counted.begin(), diff_counted.end(), 0);
            std::fill(diff_print.begin(), diff_print.end(), 0);
            for (std::size_t r = 0; r < rows.size(); ++r) {
                const int i = rows[r];
                const int offset = static_cast<int>(std::lround(shape.at(i)));
                const int from = std::max(0, -offset),
                          to = std::min(columns - 1, band.last_valid[i] - offset);
                if (from <= to) {
                    ++diff_counted[from];
                    --diff_counted[to + 1];
                }
                const int pfrom = std::max(0, -offset),
                          pto = std::min(columns, band.first_valid[i] - offset);
                if (pfrom < pto) {
                    ++diff_print[pfrom];
                    --diff_print[pto];
                }
                for (const int j : active_cols[r]) {
                    const int c = j - offset;
                    if (c >= 0 && c < columns)
                        ++hits[c];
                }
            }
            int counted = 0, in_print = 0;
            for (int c = 0; c < columns; ++c) {
                counted += diff_counted[c];
                in_print += diff_print[c];
                support[c] = !in_print && counted >= min_counted ? hits[c] * inv_rows : 0.;
            }
            for (int c = 0; c < columns; ++c) {
                bool peak = support[c] >= .4;
                for (int n = std::max(0, c - 3); peak && n <= std::min(columns - 1, c + 3); ++n)
                    peak = support[n] < support[c] || (support[n] == support[c] && n >= c);
                if (peak)
                    candidates.push_back({double(c), shape.b, shape.q, support[c]});
            }
        }
    std::sort(candidates.begin(), candidates.end(),
              [](const auto &x, const auto &y) { return x.support > y.support; });
    std::vector<LeafCurve> curves;
    const double apart = 3. * band.pixel / band.step;
    for (const auto &candidate : candidates)
        if (std::none_of(curves.begin(), curves.end(), [&](const auto &curve) {
                return std::abs(curve.c - candidate.c) < apart;
            }))
            curves.push_back(candidate);
    std::sort(curves.begin(), curves.end(), [](const auto &x, const auto &y) { return x.c < y.c; });
    return curves;
}

struct EdgeMaterial {
    double ratio = 1., hue = 0., paper_beyond = 1., width = -1., resumed_ratio = -1.;
    double resumed_hue = 0., valley = 0., rule = 0., hue_step = 0.;
    std::size_t rows = 0;
};
EdgeMaterial edgeMaterial(const SideBand &band, const LeafCurve &curve,
                          const std::vector<int> &rows) {
    const double pixel = band.pixel, step = band.step;
    const cv::Mat &Y = band.Y, &R = band.R, &G = band.G;
    const auto columns = [&](double pixels) {
        return std::max(2, static_cast<int>(std::lround(pixels * pixel / step)));
    };
    const int gap = std::max(band.line_window + 1, columns(12)), strip = columns(6),
              around = columns(16), near = columns(3),
              dark_run = std::max(strip, static_cast<int>(.02 * band.across_size / step));
    std::vector<double> ratios, hues, papers, widths, resumed, resumed_hues, valleys, rules;
    std::vector<double> red, green;
    for (const int i : rows) {
        const int j = static_cast<int>(std::lround(curve.at(i))), last = band.last_valid[i];
        const int beyond_gap = std::min(gap, (last - j) / 3),
                  beyond_strip = std::min(strip, last - j - beyond_gap + 1),
                  inside_gap = std::min(gap, j / 3),
                  inside_strip = std::min(strip, j - inside_gap + 1);
        if (inside_gap < 2 || inside_strip < 2 || beyond_gap < 2 || beyond_strip < 2)
            continue;
        double y_in = 0., y_out = 0., r_in = 0., r_out = 0., g_in = 0., g_out = 0., paper = 0.;
        int clean = 0;
        for (int k = 0; k < inside_strip; ++k)
            if (band.I.at<float>(i, j - inside_gap - k) <= .5f) {
                y_in += Y.at<float>(i, j - inside_gap - k);
                r_in += R.at<float>(i, j - inside_gap - k);
                g_in += G.at<float>(i, j - inside_gap - k);
                ++clean;
            }
        if (!clean)
            continue;
        for (int k = 0; k < beyond_strip; ++k) {
            y_out += Y.at<float>(i, j + beyond_gap + k);
            r_out += R.at<float>(i, j + beyond_gap + k);
            g_out += G.at<float>(i, j + beyond_gap + k);
            paper += band.paper.at<float>(i, j + beyond_gap + k);
        }
        y_in /= clean;
        r_in /= clean;
        g_in /= clean;
        y_out /= beyond_strip;
        r_out /= beyond_strip;
        g_out /= beyond_strip;
        float darkest = std::numeric_limits<float>::infinity();
        for (int k = j - inside_gap + 1; k < j + beyond_gap; ++k)
            darkest = std::min(darkest, Y.at<float>(i, k));
        valleys.push_back((std::min(y_in, y_out) - darkest) / std::max(1., y_in));
        float centre = std::numeric_limits<float>::infinity();
        for (int k = j - 1; k <= j + 1; ++k)
            centre = std::min(centre, Y.at<float>(i, k));
        rules.push_back(
            (std::min(Y.at<float>(i, j - near - 1), Y.at<float>(i, j + near + 1)) - centre) /
            std::max(1., y_in));
        ratios.push_back(y_out / std::max(1., y_in));
        hues.push_back(std::hypot(r_in - r_out, g_in - g_out) * 1000.);
        red.push_back(r_in - r_out);
        green.push_back(g_in - g_out);
        papers.push_back(paper / beyond_strip);
        if (j - around >= 0 && j + around <= last) {
            const int flank = std::max(2, around / 4);
            double inside = 0., outside = 0.;
            for (int k = 0; k < flank; ++k) {
                inside += Y.at<float>(i, j - around + k);
                outside += Y.at<float>(i, j + around - k);
            }
            inside /= flank;
            outside /= flank;
            const double change = outside - inside;
            if (std::abs(change) >= .05 * band.y_ref[i]) {
                int fifth = -1, four_fifths = -1;
                for (int k = j - around; k <= j + around; ++k) {
                    const double made = (Y.at<float>(i, k) - inside) / change;
                    if (fifth < 0 && made >= .2)
                        fifth = k;
                    if (four_fifths < 0 && made >= .8)
                        four_fifths = k;
                }
                if (fifth >= 0 && four_fifths >= 0)
                    widths.push_back(std::abs(four_fifths - fifth) * step / pixel);
            }
        }
        for (int k = j + gap; k <= std::min(last - 3 * strip, j + gap + dark_run); ++k) {
            double y = 0., r = 0., g = 0.;
            for (int n = 0; n < strip; ++n) {
                y += Y.at<float>(i, k + n);
                r += R.at<float>(i, k + n);
                g += G.at<float>(i, k + n);
            }
            if (y / strip / std::max(1., y_in) > .8) {
                resumed.push_back(y / strip / std::max(1., y_in));
                resumed_hues.push_back(std::hypot(r_in - r / strip, g_in - g / strip) * 1000.);
                break;
            }
        }
    }
    EdgeMaterial material;
    material.rows = ratios.size();
    if (ratios.empty())
        return material;
    material.ratio = clampedRankQuantileOrNaN(ratios, .5);
    material.hue = clampedRankQuantileOrNaN(hues, .5);
    material.hue_step =
        1000. * std::hypot(clampedRankQuantileOrNaN(red, .5), clampedRankQuantileOrNaN(green, .5));
    material.paper_beyond = clampedRankQuantileOrNaN(papers, .5);
    material.valley = clampedRankQuantileOrNaN(valleys, .5);
    material.rule = clampedRankQuantileOrNaN(rules, .5);
    if (widths.size() * 3 >= ratios.size())
        material.width = clampedRankQuantileOrNaN(widths, .5);
    if (resumed.size() * 2 >= ratios.size()) {
        material.resumed_ratio = clampedRankQuantileOrNaN(resumed, .5);
        material.resumed_hue = clampedRankQuantileOrNaN(resumed_hues, .5);
    }
    return material;
}

std::vector<double> tracedPath(const SideBand &band, const LeafCurve &curve,
                               const std::vector<int> &rows) {
    constexpr int kRows = SideBand::kRows;
    const int drift = std::max(2, static_cast<int>(std::lround(3. * band.pixel / band.step)));
    const auto nearest = [&](int i, double around) -> std::optional<int> {
        const int at = static_cast<int>(std::lround(around));
        for (int offset = 0; offset <= 3 * drift; ++offset)
            for (const int m : {at + offset, at - offset})
                if (m >= std::max(0, band.first_valid[i]) && m <= band.last_valid[i] &&
                    band.straight.at<float>(i, m) >= (offset <= drift ? .8f : 1.6f))
                    return m;
        return std::nullopt;
    };
    std::vector<double> path(kRows);
    for (int i = 0; i < kRows; ++i)
        path[i] = curve.at(i);
    int start = -1;
    for (const int i : rows)
        if (nearest(i, curve.at(i)) &&
            (start < 0 || std::abs(i - (kRows - 1) / 2.) < std::abs(start - (kRows - 1) / 2.)))
            start = i;
    if (start < 0)
        return path;
    path[start] = *nearest(start, curve.at(start));
    for (const int direction : {-1, 1})
        for (int i = start + direction, previous = start; i >= 0 && i < kRows;
             previous = i, i += direction) {
            const double predicted = path[previous] + curve.at(i) - curve.at(previous);
            path[i] =
                band.last_valid[i] >= 0 ? nearest(i, predicted).value_or(predicted) : predicted;
        }
    std::vector<double> smooth(kRows);
    for (int i = 0; i < kRows; ++i) {
        std::vector<double> window;
        for (int k = std::max(0, i - 4); k <= std::min(kRows - 1, i + 4); ++k)
            window.push_back(path[k]);
        smooth[i] = clampedRankQuantileOrNaN(window, .5);
    }
    return smooth;
}

std::optional<double> stavesResume(const std::vector<StaffTrace> &staves, const PageModel &model,
                                   const cv::Mat &luminance, int side, double from, double to,
                                   double pixel, double least) {
    if (side > 1 || staves.size() < 2 || !(to > from))
        return std::nullopt;
    const double outward = side == 0 ? -1. : 1.;
    const auto sample = [&](cv::Point2d flat) {
        const auto point = model.forward(flat);
        if (!detail::finite(point) || point.x < 0 || point.y < 0 || point.x > luminance.cols - 2 ||
            point.y > luminance.rows - 2)
            return -1.f;
        const int x = static_cast<int>(point.x), y = static_cast<int>(point.y);
        const float fx = static_cast<float>(point.x - x), fy = static_cast<float>(point.y - y);
        return (1 - fy) *
                   ((1 - fx) * luminance.at<float>(y, x) + fx * luminance.at<float>(y, x + 1)) +
               fy * ((1 - fx) * luminance.at<float>(y + 1, x) +
                     fx * luminance.at<float>(y + 1, x + 1));
    };
    struct Lines {
        std::array<double, 5> y;
        double space;
    };
    std::vector<Lines> lines;
    for (const auto &staff : staves) {
        if (staff.x.empty())
            continue;
        const auto &rows = side == 0 ? staff.y.front() : staff.y.back();
        const double x = side == 0 ? staff.x.front() : staff.x.back();
        Lines flat;
        bool known = true;
        for (int k = 0; k < 5; ++k) {
            const auto point = model.inverse(cv::Point2d(x, rows[k]));
            known = known && std::isfinite(rows[k]) && detail::finite(point);
            flat.y[k] = point.y;
        }
        flat.space = (flat.y[4] - flat.y[0]) / 4.;
        if (known && flat.space > 0.)
            lines.push_back(flat);
    }
    if (lines.size() < 2)
        return std::nullopt;
    const double step = 2. * pixel;
    const int count = static_cast<int>((to - from) / step);
    std::vector<double> found(count, 0.);
    for (int n = 0; n < count; ++n) {
        const double across = from + outward * n * step;
        int seen = 0, ruled = 0;
        for (const auto &staff : lines) {
            double best = -1.;
            bool sampled = false;
            for (double shift = -.4; shift <= .41; shift += .1) {
                std::vector<double> on, between;
                for (int k = 0; k < 5; ++k) {
                    const double y = staff.y[k] + shift * staff.space;
                    on.push_back(sample({across, y}));
                    if (k < 4)
                        between.push_back(sample({across, y + .5 * staff.space}));
                }
                if (*std::min_element(on.begin(), on.end()) < 0 ||
                    *std::min_element(between.begin(), between.end()) < 0)
                    continue;
                sampled = true;
                const double paper = clampedRankQuantileOrNaN(between, .5);
                best = std::max(best,
                                (paper - clampedRankQuantileOrNaN(on, .5)) / std::max(1., paper));
            }
            seen += sampled;
            ruled += best >= .08;
        }
        found[n] = seen >= 2 ? double(ruled) / seen : 0.;
    }
    std::optional<double> resumed;
    bool gap = false;
    int run = 0;
    const int least_run = std::max(3, static_cast<int>(least / step));
    for (int n = 0; n < count; ++n) {
        if (found[n] < .5) {
            gap = gap || n > 0;
            run = 0;
            continue;
        }
        if (gap && ++run >= least_run)
            resumed = from + outward * n * step;
    }
    return resumed;
}

bool sheetAt(const SideBand &band, int i, int j, double paper) {
    const double brightness = band.Y.at<float>(i, j) / paper,
                 chroma =
                     std::hypot(band.R.at<float>(i, j) - 1. / 3, band.G.at<float>(i, j) - 1. / 3) *
                     1000.;
    return brightness >= .55 && brightness <= 1.6 && chroma < 60.;
}

bool stopsShort(const SideBand &band, const LeafCurve &curve, const std::vector<int> &page_rows,
                double across_size, double paper) {
    constexpr int kRows = SideBand::kRows;
    const double pixel = band.pixel, step = band.step;
    const int flank = std::max(4, static_cast<int>(std::lround(12 * pixel / step))),
              drift = std::max(2, static_cast<int>(std::lround(3. * pixel / step))),
              look = std::max(3 * drift, static_cast<int>(.02 * across_size / step));
    int extended = 0, counted = 0;
    for (const int direction : {-1, 1}) {
        int i = direction < 0 ? page_rows.front() : page_rows.back();
        double j = curve.at(i);
        const int at = static_cast<int>(std::lround(j));
        const auto edgeAt = [&](int m) {
            return m >= 0 && m <= band.last_valid[i] && band.straight.at<float>(i, m) >= .8f;
        };
        for (int offset = 0; offset <= look; ++offset)
            if (edgeAt(at + offset) || edgeAt(at - offset)) {
                j = edgeAt(at + offset) ? at + offset : at - offset;
                break;
            }
        for (i += direction; i >= 0 && i < kRows; i += direction) {
            const int last = band.last_valid[i], here = static_cast<int>(std::lround(j));
            if (last < 0 || here - flank < 0 || here + flank > last)
                continue;
            float best = 0.f;
            int best_at = here;
            for (int m = std::max(0, here - drift); m <= std::min(last, here + drift); ++m)
                if (band.straight.at<float>(i, m) > best) {
                    best = band.straight.at<float>(i, m);
                    best_at = m;
                }
            const bool edge = best >= .8f;
            if (edge)
                j = best_at;
            const double across = band.Y.at<float>(i, here + flank) /
                                  std::max(1.f, band.Y.at<float>(i, here - flank));
            const bool continues = sheetAt(band, i, here - flank, paper) &&
                                   sheetAt(band, i, here + flank, paper) &&
                                   std::abs(across - 1.) < .1;
            counted += edge || continues;
            extended += edge;
        }
    }
    return counted >= .1 * kRows && extended < .3 * counted;
}

double &sideOf(FlatRect &rect, int side) {
    return side == 0 ? rect.x0 : side == 1 ? rect.x1 : side == 2 ? rect.y0 : rect.y1;
}

std::optional<double> gutterMargin(const SideBand &band, const std::vector<int> &rows, double edge,
                                   json &record) {
    const double span = band.across_size / band.step;
    const int flank = std::max(5, cvRound(.012 * span)), stride = std::max(2, flank / 5);
    if (rows.size() < 80 || edge < 0. || edge > .07 * span)
        return std::nullopt;
    cv::Mat light;
    cv::GaussianBlur(band.Y, light, {0, 1}, std::max(.8, .00055 * span));
    const int width = std::min(light.cols, cvRound(edge + .07 * span) + flank + 1);
    cv::Mat paper_light(light.rows, width, CV_32F);
    for (const int i : rows) {
        auto *dst = paper_light.ptr<float>(i);
        for (int j = 0; j < width; ++j) {
            std::array<float, 11> values;
            for (int k = 0; k < 11; ++k)
                values[k] = light.at<float>(std::clamp(i + k - 5, 0, light.rows - 1), j);
            std::nth_element(values.begin(), values.begin() + 5, values.end());
            dst[j] = values[5];
        }
    }
    std::vector<double> cuts;
    int gap = 0, longest = 0;
    for (const int i : rows) {
        const int last = std::min(band.last_valid[i] - flank, cvRound(edge + .07 * span));
        const auto *y = paper_light.ptr<float>(i);
        double best = 0.;
        int cut = -1;
        for (int j = std::max(flank, cvRound(edge + .008 * span)); j <= last; ++j) {
            const double inner = y[j - flank], outer = y[j + flank];
            if (inner < .42 * band.y_ref[i] || outer < .4 * band.y_ref[i] || y[j] > .87 * inner ||
                y[j] > .86 * outer || y[j] > .95 * y[j - stride] || y[j] > .95 * y[j + stride])
                continue;
            const double score =
                std::min(inner, outer) - y[j] + .5 * (y[j - stride] + y[j + stride] - 2 * y[j]);
            if (score > best) {
                cut = j;
                best = score;
            }
        }
        if (cut < 0) {
            longest = std::max(longest, ++gap);
            continue;
        }
        cuts.push_back(cut);
        gap = 0;
    }
    if (cuts.size() < .70 * rows.size() || longest > .13 * rows.size())
        return std::nullopt;
    const double mid = clampedRankQuantileOrNaN(cuts, .5);
    cuts.erase(std::remove_if(cuts.begin(), cuts.end(),
                              [&](double x) { return std::abs(x - mid) > .022 * span; }),
               cuts.end());
    if (cuts.size() < .68 * rows.size())
        return std::nullopt;
    const double low = clampedRankQuantileOrNaN(cuts, .03);
    const double high = clampedRankQuantileOrNaN(cuts, .97);
    record["gutter_rows"] = cuts.size();
    record["gutter_extent_pixels"] = {(low - edge) * band.step / band.pixel,
                                      (high - edge) * band.step / band.pixel};
    if (high - low > .036 * span || low - edge < .009 * span)
        return std::nullopt;
    const int at = cvRound(low - .005 * span);
    int paper = 0;
    for (const int i : rows) {
        if (band.last_valid[i] < at)
            continue;
        const auto *y = light.ptr<float>(i);
        const double start = std::max(.5 * band.y_ref[i], static_cast<double>(y[cvRound(edge)]));
        bool continuous = true;
        for (int j = cvRound(edge); j <= at; j += stride)
            if (y[j] < .55 * start || y[j] < .4 * band.y_ref[i]) {
                continuous = false;
                break;
            }
        paper += continuous;
    }
    record["gutter_paper_rows"] = paper;
    if (paper < .76 * rows.size())
        return std::nullopt;
    record["gutter_margin_pixels"] = at * band.step / band.pixel;
    return at;
}

std::optional<double> marginalPrint(const SideBand &band, const std::vector<int> &rows, double edge,
                                    json &record) {
    const double span = band.across_size / band.step;
    const double limit = band.vertical ? .045 : .10;
    const int reach = std::min(band.columns - 1, cvRound(limit * span));
    const int flank = std::max(3, cvRound(.005 * span));
    if (rows.size() < 40 || edge < 0 || edge > (limit - .015) * span || reach <= 2 * flank)
        return std::nullopt;
    std::vector<double> ends;
    for (const int i : rows) {
        const int last = std::min(band.last_valid[i], reach);
        const auto *y = band.Y.ptr<float>(i);
        int end = -1;
        for (int j = std::max(flank, cvRound(edge) - flank); j + flank <= last; ++j) {
            if (y[j] > .65 * y[j - flank] || y[j] > .65 * y[j + flank] ||
                std::min(y[j - flank], y[j + flank]) < .55 * band.y_ref[i])
                continue;
            if (band.M.at<float>(i, j) > .5f || band.I.at<float>(i, j) > .5f)
                end = j;
        }
        if (end > edge)
            ends.push_back(end);
    }
    record["margin_ink_rows"] = ends.size();
    if (ends.size() < 4 || ends.size() > .4 * rows.size())
        return std::nullopt;
    const int at = cvRound(clampedRankQuantileOrNaN(ends, .98)) + 2 * flank;
    int supported = 0;
    for (const int i : rows) {
        if (band.last_valid[i] < at || band.Y.at<float>(i, at) < .55 * band.y_ref[i])
            continue;
        const bool observed = !band.P.empty() && band.P.at<float>(i, at) > .5f;
        bool continuous = true;
        for (int j = at; j > edge && j >= flank; j -= flank) {
            const int inner = j - flank;
            const double change = std::hypot(band.R.at<float>(i, j) - band.R.at<float>(i, inner),
                                             band.G.at<float>(i, j) - band.G.at<float>(i, inner));
            if (band.Y.at<float>(i, inner) < .55 * band.y_ref[i] || (!observed && change > .04)) {
                continuous = false;
                break;
            }
        }
        supported += continuous;
    }
    record["margin_paper_rows"] = supported;
    record["margin_candidate_pixels"] = at * band.step / band.pixel;
    if (supported < .65 * rows.size())
        return std::nullopt;
    return at;
}
} // namespace

namespace detail {
std::pair<std::optional<SideEdge>, LeafEdge>
leafSide(const SideEdge &found, const FlatRect &observed, const FlatRect &grown,
         const PageModel &model, const std::vector<StaffTrace> &staves, const FineSurface &fine,
         const cv::Mat &blocked, bool slip, json &record) {
    constexpr int kRows = SideBand::kRows;
    const int side = found.side;
    const bool vertical = side < 2;
    const double outward = side == 0 || side == 2 ? -1. : 1.;
    const double across_size = vertical ? observed.width() : observed.height();
    const cv::Size frame = fine.luminance.size();
    record.erase("leaf_choice");
    SideEdge reach = found;
    if (slip) {
        const double first = found.along.front(), last = found.along.back(), length = last - first;
        for (std::size_t i = 0; i < reach.along.size(); ++i) {
            reach.along[i] = first - length + 3. * length * i / (reach.along.size() - 1.);
            reach.across[i] = found.at(reach.along[i]);
        }
    }
    for (std::size_t i = 0; i < reach.along.size(); ++i)
        reach.across[i] +=
            outward * (frameDistance(model, frame, side, reach.along[i], reach.across[i],
                                     10. * std::max(observed.width(), observed.height())) +
                       .01 * across_size);
    FlatRect inner = observed, reached = grown;
    const double attached = outward * (sideOf(reached, side) - sideOf(inner, side));
    sideOf(inner, side) +=
        outward *
        ((attached > 0. && attached <= .03 * across_size ? attached : 0.) - .01 * across_size);
    auto made = sideBand(reach, inner, model, fine, blocked);
    if (!made)
        return {std::nullopt, {}};
    auto &band = *made;
    measureEdgeEvidence(band);
    widenLines(band);
    const double pixel = band.pixel, step = band.step;
    std::vector<int> page_rows;
    const double first_along = vertical ? observed.y0 : observed.x0,
                 last_along = vertical ? observed.y1 : observed.x1;
    for (const int i : band.rows) {
        const double along = band.along0 + i * band.along_step;
        if (along >= first_along && along <= last_along)
            page_rows.push_back(i);
    }
    if (page_rows.size() < 8)
        return {std::nullopt, {}};
    const auto curves = leafCurves(band, page_rows);
    const double stack_reach = std::max(40. * pixel, .03 * across_size) / step;
    std::vector<double> found_columns;
    for (const int i : page_rows)
        found_columns.push_back(outward *
                                (found.at(band.along0 + i * band.along_step) - band.start) / step);
    const double found_at = clampedRankQuantileOrNaN(found_columns, .5);
    std::vector<double> y_refs;
    for (const int i : page_rows)
        y_refs.push_back(band.y_ref[i]);
    const double y_paper = clampedRankQuantileOrNaN(y_refs, .5);
    const auto sheetLike = [&](int i, int j) { return sheetAt(band, i, j, y_paper); };
    {
        const int far = static_cast<int>(.2 * across_size / step),
                  clear = 2 * std::max(4, static_cast<int>(std::lround(6 * pixel / step)));
        std::vector<double> shares;
        for (std::size_t n = 0; n < page_rows.size(); ++n) {
            const int i = page_rows[n],
                      from = std::max(0, static_cast<int>(std::lround(found_columns[n]))) + clear;
            int sheet = 0;
            for (int j = from; j <= std::min(band.last_valid[i], from + far); j += 2)
                sheet += sheetLike(i, j);
            shares.push_back(sheet / (far / 2 + 1.));
        }
        record["sheet_beyond"] = clampedRankQuantileOrNaN(shares, .5);
    }
    double print_reach = 0.;
    if (const auto resumed = stavesResume(
            staves, model, fine.luminance, side, band.start,
            band.start + outward * band.last_valid[page_rows[page_rows.size() / 2]] * step, pixel,
            .05 * across_size)) {
        print_reach = outward * (*resumed - band.start) / step;
        record["staves_resume_pixels"] = print_reach * step / pixel;
    }
    const bool found_in_print = found_at <= print_reach;
    bool beyond_found = found_in_print || slip;
    record["leaf_band"] = {{"curves", curves.size()}, {"found_pixels", found_at * step / pixel}};
    record.erase("leaf");
    const int flank = std::max(4, static_cast<int>(std::lround(12 * pixel / step)));
    std::optional<LeafCurve> chosen;
    std::string reason;
    LeafEdge kind;
    for (std::size_t k = 0; k < curves.size() && !chosen; ++k) {
        const auto &curve = curves[k];
        const bool outside = curve.c > found_at + 2. * pixel / step && !beyond_found;
        if (outside && (staves.size() < 4 || record.value("refined", "") != "coarse" ||
                        (curve.c - found_at) * step > .16 * across_size))
            break;
        if ((slip && curve.c <= found_at + 16. * pixel / step) || curve.c <= print_reach)
            continue;
        const auto material = edgeMaterial(band, curve, page_rows);
        const bool object = stopsShort(band, curve, page_rows, across_size, y_paper);
        int crossing = 0, print_beyond = 0;
        const int beyond_reach = static_cast<int>(.03 * across_size / step);
        for (const int i : band.rows) {
            const int j = static_cast<int>(std::lround(curve.at(i)));
            crossing += j >= 0 && j <= band.last_valid[i] && band.I.at<float>(i, j) > .5f;
            for (int k = std::max(0, j + flank);
                 k <= std::min(band.last_valid[i], j + flank + beyond_reach); ++k)
                if (band.I.at<float>(i, k) > .5f) {
                    ++print_beyond;
                    break;
                }
        }
        double paper_far = 0.;
        if (!band.P.empty())
            for (const int i : page_rows) {
                const int j = static_cast<int>(std::lround(curve.at(i) + 3. * stack_reach));
                paper_far += (j >= 0 && j < band.columns && band.P.at<float>(i, j) > .5f) /
                             double(page_rows.size());
            }
        std::vector<double> lines;
        for (const int i : page_rows) {
            const int j = static_cast<int>(std::lround(curve.at(i)));
            int count = 0;
            for (int m = std::max(0, j + band.line_window + 1);
                 m <= std::min<double>(band.last_valid[i], j + stack_reach); ++m)
                count += band.straight.at<float>(i, m) >= .8f;
            lines.push_back(count);
        }
        const double followers = clampedRankQuantileOrNaN(lines, .5);
        const bool rule = material.rule > .3;
        const bool sharp = material.width >= 0. && material.width <= 10.;
        const bool stepped = std::abs(material.ratio - 1.) >= .06 || material.hue >= 8.;
        const bool resumes_same = material.resumed_ratio >= .9 && material.resumed_ratio <= 1.1 &&
                                  material.resumed_hue < 8.;
        const bool paper_beyond = material.paper_beyond >= .45;
        const bool supported = curve.support >= .5, clear = print_beyond <= .05 * band.rows.size(),
                   faint = material.valley < .3 && material.rule < .2;
        const bool background = supported && !paper_beyond && stepped && !resumes_same;
        const bool close_to_print = curve.c * step < .015 * across_size && !staves.empty();
        const bool distinct = std::abs(material.ratio - 1.) >= .06 || material.hue_step >= 8.;
        const bool consistent =
            distinct && material.rows >= .5 * page_rows.size() && curve.support >= .65;
        const bool sheet =
            supported && sharp && stepped && paper_beyond && (!close_to_print || consistent);
        const bool striated = faint && !(side >= 2 && !staves.empty()) && paper_far <= .5 &&
                              followers >= 2 && paper_beyond && material.valley >= .05 &&
                              (!close_to_print || distinct || (!crossing && !print_beyond));
        const json measured = {{"at_pixels", curve.c * step / pixel},
                               {"tilt", curve.b},
                               {"bow_pixels", curve.q * step / pixel},
                               {"support", curve.support},
                               {"ratio", material.ratio},
                               {"hue", material.hue},
                               {"hue_step", material.hue_step},
                               {"paper_beyond", material.paper_beyond},
                               {"width_pixels", material.width},
                               {"resumed_ratio", material.resumed_ratio},
                               {"valley", material.valley},
                               {"rule", material.rule},
                               {"followers", followers},
                               {"paper_past", paper_far},
                               {"crossing_rows", crossing},
                               {"print_beyond_rows", print_beyond}};
        if (outside) {
            const bool strong_edge =
                background && material.hue_step > 16. && material.paper_beyond < .25;
            const bool binding = vertical && sheet && material.valley > .09 &&
                                 material.hue_step > 8. && material.ratio < .94;
            const bool abrupt = strong_edge && material.hue_step > 32. &&
                                material.paper_beyond < .1 && material.ratio < .7;
            if ((!strong_edge && !binding) || curve.support < (abrupt ? .65 : .7) || object ||
                !clear)
                continue;
            int connected = 0;
            for (const int i : page_rows) {
                const int j = cvRound(curve.at(i));
                if (j > band.last_valid[i] || j <= found_at)
                    continue;
                int paper = 0;
                for (int s = 1; s <= 7; ++s) {
                    const int at = cvRound(found_at + (j - found_at) * s / 8.);
                    if (at >= 0 && at <= band.last_valid[i] &&
                        (sheetLike(i, at) || (!band.P.empty() && band.P.at<float>(i, at) > .5f)))
                        ++paper;
                }
                connected += paper >= 6;
            }
            record["extended_support"] = connected / static_cast<double>(page_rows.size());
            if (connected < (curve.support < .7 ? .9 : .68) * page_rows.size())
                continue;
        }
        const bool dark_bar = vertical && close_to_print && paper_beyond && material.valley > .3 &&
                              material.ratio > 1.12 && curve.c < found_at;
        if (rule || dark_bar || crossing > .03 * band.rows.size())
            continue;
        if (object) {
            beyond_found = beyond_found || std::abs(curve.c - found_at) <= 4. * pixel / step;
            continue;
        }
        if (clear && (background || sheet || striated)) {
            chosen = curve;
            reason = background ? "background beyond"
                     : sheet    ? "another sheet beyond"
                                : "striated beyond";
            kind = {background ? LeafBeyond::Background : LeafBeyond::Sheet,
                    std::clamp(curve.support, 0., 1.)};
            record["leaf"] = measured;
        }
    }
    SideEdge result;
    result.side = side;
    result.step = step;
    if (!chosen) {
        if (!slip && staves.size() >= 4 &&
            (vertical ||
             (record.value("refined", "") == "coarse" && attached > .03 * across_size))) {
            auto margin = marginalPrint(band, page_rows, found_at, record);
            if (vertical && !found_in_print)
                if (auto gutter = gutterMargin(band, page_rows, found_at, record))
                    margin = std::max(margin.value_or(0.), *gutter);
            if (margin) {
                result = found;
                for (auto &point : result.across)
                    point = band.start +
                            outward * std::max(outward * (point - band.start), *margin * step);
                record["margin_print_pixels"] = *margin * step / pixel;
                return {std::move(result), {}};
            }
        }
        if (!found_in_print && !slip) {
            int framed = 0, bounded = 0;
            for (std::size_t n = 0; n < page_rows.size(); ++n) {
                const int i = page_rows[n];
                if (band.last_valid[i] - found_columns[n] > 4. * pixel / step)
                    continue;
                ++(band.meets_frame[i] ? framed : bounded);
            }
            const auto most = [&](int rows) { return 2 * rows >= int(page_rows.size()); };
            return {std::nullopt,
                    {most(framed)    ? LeafBeyond::Frame
                     : most(bounded) ? LeafBeyond::Facing
                                     : LeafBeyond::Unknown,
                     most(framed) || most(bounded) ? 1. : 0.}};
        }
        int samples = 0, sheet = 0;
        for (std::size_t n = 0; n < page_rows.size(); ++n)
            for (int j = std::max(0, static_cast<int>(std::lround(found_columns[n])));
                 j <= band.last_valid[page_rows[n]]; j += 2, ++samples)
                sheet += sheetLike(page_rows[n], j);
        if (4 * sheet < samples)
            return {std::nullopt, {}};
        for (int i = 0; i < kRows; ++i) {
            const double along = band.along0 + i * band.along_step;
            result.along.push_back(along);
            result.across.push_back(band.last_valid[i] >= 0
                                        ? band.start + outward * band.last_valid[i] * step
                                        : found.at(along));
        }
        const auto framed = std::count(band.meets_frame.begin(), band.meets_frame.end(), 1);
        record["leaf_choice"] = "paper to the frame";
        return {std::move(result),
                LeafEdge{2 * framed >= kRows ? LeafBeyond::Frame : LeafBeyond::Facing, 1.}};
    }
    const auto path = tracedPath(band, *chosen, page_rows);
    const bool past_found = chosen->c > found_at + 2. * pixel / step;
    const bool binding = past_found && kind.beyond == LeafBeyond::Sheet && vertical &&
                         record.contains("extended_support");
    const double inner_limit = binding
                                   ? clampedRankQuantileOrNaN(path, .03) - .004 * across_size / step
                                   : std::numeric_limits<double>::infinity();
    for (int i = 0; i < kRows; ++i) {
        const double along = band.along0 + i * band.along_step,
                     at = band.start + outward * std::min(path[i], inner_limit) * step;
        result.along.push_back(along);
        result.across.push_back(
            past_found && outward * (found.at(along) - at) > 0. ? found.at(along) : at);
    }
    record["leaf_choice"] = reason;
    return {std::move(result), kind};
}

std::array<cv::Point2d, 4> pageCorners(const std::vector<SideEdge> &sides) {
    const auto corner = [](const SideEdge &upright, const SideEdge &level) {
        double x = clampedRankQuantileOrNaN(upright.across, .5),
               y = clampedRankQuantileOrNaN(level.across, .5);
        for (int k = 0; k < 6; ++k) {
            x = upright.at(y);
            y = level.at(x);
        }
        return cv::Point2d(x, y);
    };
    return {corner(sides[0], sides[2]), corner(sides[1], sides[2]), corner(sides[1], sides[3]),
            corner(sides[0], sides[3])};
}

std::vector<cv::Point> pageOutline(const std::vector<SideEdge> &sides, const PageModel &model) {
    const auto [top_left, top_right, bottom_right, bottom_left] = pageCorners(sides);
    constexpr int kSteps = 200;
    std::vector<cv::Point2d> flat;
    for (int k = 0; k <= kSteps; ++k) {
        const double x = top_left.x + (top_right.x - top_left.x) * k / kSteps;
        flat.emplace_back(x, sides[2].at(x));
    }
    for (int k = 0; k <= kSteps; ++k) {
        const double y = top_right.y + (bottom_right.y - top_right.y) * k / kSteps;
        flat.emplace_back(sides[1].at(y), y);
    }
    for (int k = 0; k <= kSteps; ++k) {
        const double x = bottom_right.x + (bottom_left.x - bottom_right.x) * k / kSteps;
        flat.emplace_back(x, sides[3].at(x));
    }
    for (int k = 0; k <= kSteps; ++k) {
        const double y = bottom_left.y + (top_left.y - bottom_left.y) * k / kSteps;
        flat.emplace_back(sides[0].at(y), y);
    }
    std::vector<cv::Point> outline;
    for (const auto &point : model.forward(flat))
        if (detail::finite(point))
            outline.emplace_back(cvRound(point.x), cvRound(point.y));
    return outline;
}

std::vector<cv::Point> regionOutline(const cv::Mat &region) {
    const cv::Rect bounds = cv::boundingRect(region);
    if (bounds.empty())
        return {};
    const int size = std::max(3, static_cast<int>(std::min(bounds.width, bounds.height) * .01)) | 1;
    cv::Mat opened;
    detail::morphologyEx(region, opened, cv::MORPH_OPEN,
                         cv::getStructuringElement(cv::MORPH_ELLIPSE, {size, size}));
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(opened, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty())
        return {};
    const auto largest =
        std::max_element(contours.begin(), contours.end(), [](const auto &a, const auto &b) {
            return cv::contourArea(a) < cv::contourArea(b);
        });
    std::vector<cv::Point> simplified;
    cv::approxPolyDP(*largest, simplified, 1., true);
    return simplified;
}

std::vector<cv::Point> workingOutline(const FlatRect &rect, const PageModel &model, double scale) {
    std::vector<cv::Point2d> flat;
    for (int k = 0; k <= 16; ++k) {
        const double t = k / 16.;
        flat.emplace_back(rect.x0 + rect.width() * t, rect.y0);
    }
    for (int k = 0; k <= 16; ++k)
        flat.emplace_back(rect.x1, rect.y0 + rect.height() * k / 16.);
    for (int k = 0; k <= 16; ++k)
        flat.emplace_back(rect.x1 - rect.width() * k / 16., rect.y1);
    for (int k = 0; k <= 16; ++k)
        flat.emplace_back(rect.x0, rect.y1 - rect.height() * k / 16.);
    std::vector<cv::Point> polygon;
    for (const auto &point : model.forward(flat))
        if (detail::finite(point))
            polygon.emplace_back(cvRound(point.x * scale), cvRound(point.y * scale));
    return polygon;
}
} // namespace detail
} // namespace dewarper
