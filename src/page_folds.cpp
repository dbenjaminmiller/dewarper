#include "fold_bounds.hpp"
#include "page_boundary.hpp"
#include "dewarper/page_folds.hpp"
#include "parallel.hpp"
#include "gpu_analysis.hpp"
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>

namespace dewarper {
namespace {
using json = nlohmann::json;

constexpr int kWorkingSize = 1500;
constexpr double kShows = .025;

cv::Mat paperLevel(const cv::Mat &gray, double stroke) {
    constexpr double kShrink = .25;
    cv::Mat small;
    cv::resize(gray, small, {}, kShrink, kShrink, cv::INTER_AREA);
    const int size = std::max(3, static_cast<int>(std::lround(stroke * kShrink)) | 1);
    cv::morphologyEx(small, small, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, {size, size}));
    cv::blur(small, small, {3, 3});
    cv::Mat level;
    cv::resize(small, level, gray.size(), 0, 0, cv::INTER_LINEAR);
    return level;
}

cv::Mat foldEvidence(const cv::Mat &image, const cv::Mat &level, const cv::Mat &ink,
                     cv::Mat &crisp) {
    cv::Mat evidence(image.size(), CV_32F, cv::Scalar(0));
    crisp = cv::Mat(image.size(), CV_32F, cv::Scalar(0));
    constexpr int kReach = 14;
    detail::parallelChunks(image.rows, 8, [&](int begin, int end) {
        std::vector<double> sums(image.cols + 1, 0.);
        std::vector<int> counts(image.cols + 1, 0);
        for (int y = begin; y < end; ++y) {
            const float *p = image.ptr<float>(y), *l = level.ptr<float>(y);
            const auto *marked = ink.ptr<std::uint8_t>(y);
            float *e = evidence.ptr<float>(y), *c = crisp.ptr<float>(y);
            for (int k = 0; k < image.cols; ++k) {
                sums[k + 1] = sums[k] + (marked[k] ? 0. : p[k]);
                counts[k + 1] = counts[k] + !marked[k];
            }
            const auto brightest = [&](int from, int to) {
                float value = 0.f;
                for (int k = std::max(0, from); k <= std::min(image.cols - 1, to); ++k)
                    value = std::max(value, p[k]);
                return value;
            };
            const auto mean = [&](int from, int to) -> std::optional<double> {
                from = std::max(0, from);
                to = std::min(image.cols - 1, to);
                const int count = to >= from ? counts[to + 1] - counts[from] : 0;
                if (count < std::max(1, (to - from + 1) / 2))
                    return std::nullopt;
                return (sums[to + 1] - sums[from]) / count;
            };
            const auto inkIn = [&](int from, int to) {
                from = std::max(0, from);
                to = std::min(image.cols - 1, to);
                return counts[to + 1] - counts[from] < to - from + 1;
            };
            for (int x = 4; x < image.cols - 4; ++x) {
                if (marked[x - 1] || marked[x] || marked[x + 1])
                    continue;
                const double paper = std::max(20.f, l[x]);
                const bool lowest = p[x] <= p[x - 1] && p[x] <= p[x + 1];
                double thin = 0.;
                for (const int r : {2, 3})
                    thin = std::max(
                        thin, (std::min(brightest(x - r, x - 1), brightest(x + 1, x + r)) - p[x]) /
                                  paper);
                if (thin > .35)
                    continue;
                const double broad =
                    (std::min(brightest(x - 12, x - 6), brightest(x + 6, x + 12)) - p[x]) / paper;
                std::array<double, 2> step{0., 0.};
                for (const int scale : {1, 2}) {
                    const auto before = mean(x - 3 * scale, x - 1),
                               after = mean(x + 1, x + 3 * scale);
                    const auto left = mean(x - kReach * scale, x - 5 * scale),
                               right = mean(x + 5 * scale, x + kReach * scale);
                    if (!before || !after || !left || !right ||
                        std::min(*before, *after) < .65 * paper ||
                        (scale > 1 && std::min(*left, *right) < .65 * paper))
                        continue;
                    const double near = (*after - *before) / paper, far = (*right - *left) / paper;
                    const bool holds = near * far > 0. && std::abs(far) >= .5 * std::abs(near);
                    if (std::abs(near) <= .5 && std::abs(near) >= .6 * std::abs(far) &&
                        (holds || (scale == 1 && !inkIn(x - 3, x + 3))))
                        step[scale - 1] = std::abs(near);
                }
                const double line =
                    std::max(lowest ? thin : 0., lowest && broad > 2. * thin ? broad : 0.);
                c[x] = static_cast<float>(std::max(line, step[0]));
                e[x] = static_cast<float>(std::max({line, step[0], step[1]}));
            }
        }
    });
    return evidence;
}

struct Candidate {
    double middle = 0., tilt = 0.; // middle row's column, columns per row
    double support = 0.;
};

struct Colour {
    cv::Mat sum, red, green;
};

cv::Mat sharpEdges(const cv::Mat &bgr, const cv::Mat &level, const cv::Mat &ink) {
    cv::Mat colours, steps, strongest, printed;
    bgr.convertTo(colours, CV_32F);
    cv::GaussianBlur(colours, colours, {0, 0}, .7);
    cv::Sobel(colours, steps, CV_32F, 1, 0, 3, 1. / 8);
    steps = cv::abs(steps);
    cv::reduce(steps.reshape(1, static_cast<int>(steps.total())), strongest, 1, cv::REDUCE_MAX);
    cv::Mat edges = strongest.reshape(1, bgr.rows) / cv::max(level, 20.);
    cv::dilate(ink, printed, cv::Mat::ones(1, 5, CV_8U));
    edges.setTo(0., printed);
    cv::blur(edges, edges, {1, 9});
    return edges;
}

std::vector<int> seamBeside(const cv::Mat &gain, const Candidate &line, int first_paper_row,
                            int last_paper_row, int reach) {
    constexpr double kStiffness = 8.;
    const int states = 2 * reach + 1;
    const double middle_row = (gain.rows - 1) / 2.;
    const auto column = [&](int y, int state) {
        return static_cast<int>(std::lround(line.middle + line.tilt * (y - middle_row))) + state -
               reach;
    };
    const auto gained = [&](int y, int state) {
        const int x = column(y, state);
        return x >= 0 && x < gain.cols ? gain.at<float>(y, x) : 0.f;
    };
    double usual = 0.;
    for (int y = first_paper_row; y <= last_paper_row; ++y) {
        float most = 0.f;
        for (int state = 0; state < states; ++state)
            most = std::max(most, gained(y, state));
        usual += most / (last_paper_row - first_paper_row + 1);
    }
    const double sidestep = kStiffness * usual;
    std::vector<double> cost(states, 0.), next(states);
    std::vector<std::vector<int>> from(gain.rows, std::vector<int>(states));
    for (int y = 0; y < gain.rows; ++y) {
        for (int state = 0; state < states; ++state) {
            int best = state;
            for (const int beside : {state - 1, state + 1})
                if (beside >= 0 && beside < states && cost[beside] + sidestep < cost[best])
                    best = beside;
            from[y][state] = best;
            next[state] = cost[best] + (best == state ? 0. : sidestep) - gained(y, state);
        }
        std::swap(cost, next);
    }
    int state = static_cast<int>(std::min_element(cost.begin(), cost.end()) - cost.begin());
    std::vector<int> path(gain.rows);
    for (int y = gain.rows - 1; y >= 0; --y) {
        path[y] = column(y, state);
        state = from[y][state];
    }
    return path;
}
Colour colourOf(const cv::Mat &bgr) {
    cv::Mat colour;
    bgr.convertTo(colour, CV_32FC3);
    cv::GaussianBlur(colour, colour, {0, 0}, 2.);
    std::array<cv::Mat, 3> channels;
    cv::split(colour, channels.data());
    Colour result;
    result.sum = channels[0] + channels[1] + channels[2] + 1.f;
    cv::divide(channels[2], result.sum, result.red);
    cv::divide(channels[1], result.sum, result.green);
    return result;
}

std::pair<cv::Mat, cv::Mat> paperMasks(const Colour &colour, const cv::Mat &level,
                                       const cv::Mat &ink) {
    std::vector<float> levels;
    levels.reserve(static_cast<std::size_t>((level.rows + 3) / 4) * ((level.cols + 3) / 4));
    for (int y = 0; y < level.rows; y += 4) {
        const auto *row = level.ptr<float>(y);
        for (int x = 0; x < level.cols; x += 4)
            levels.push_back(row[x]);
    }
    std::nth_element(levels.begin(), levels.begin() + levels.size() * 9 / 10, levels.end());
    const float bright = std::max(40.f, levels[levels.size() * 9 / 10]);
    const cv::Mat &red = colour.red, &green = colour.green;
    cv::Mat near_ink, touching;
    cv::dilate(ink, near_ink, cv::Mat::ones(7, 7, CV_8U));
    cv::dilate(ink, touching, cv::Mat::ones(3, 3, CV_8U));
    near_ink &= ~touching;
    std::vector<float> reds, greens;
    const auto collect = [&](const cv::Mat &where, float brightness) {
        for (int y = 0; y < level.rows; y += 2) {
            const auto *lrow = level.ptr<float>(y);
            const auto *rrow = red.ptr<float>(y);
            const auto *grow = green.ptr<float>(y);
            const auto *wrow = where.empty() ? nullptr : where.ptr<std::uint8_t>(y);
            for (int x = 0; x < level.cols; x += 2)
                if ((!wrow || wrow[x]) && lrow[x] >= brightness) {
                    reds.push_back(rrow[x]);
                    greens.push_back(grow[x]);
                }
        }
    };
    collect(near_ink, .5f * bright);
    if (reds.size() < 200)
        collect({}, .9f * bright);
    const float least_strict = .5f * bright, least_loose = .3f * bright;
    if (reds.empty())
        return {level >= least_strict, level >= least_loose};
    const auto median = [](std::vector<float> values) {
        std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
        return values[values.size() / 2];
    };
    const float r0 = median(reds), g0 = median(greens);
    std::vector<float> spread(reds.size());
    for (std::size_t i = 0; i < reds.size(); ++i)
        spread[i] = std::hypot(reds[i] - r0, greens[i] - g0);
    const float base_tol = std::max(.012f, 3.f * median(spread));
    const float tol_strict2 = base_tol * base_tol;
    const float tol_loose2 = (3.f * base_tol) * (3.f * base_tol);
    cv::Mat strict(level.size(), CV_8U), loose(level.size(), CV_8U);
    detail::parallelChunks(level.rows, 16, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *lrow = level.ptr<float>(y);
            const auto *rrow = red.ptr<float>(y);
            const auto *grow = green.ptr<float>(y);
            auto *srow = strict.ptr<std::uint8_t>(y);
            auto *orow = loose.ptr<std::uint8_t>(y);
            for (int x = 0; x < level.cols; ++x) {
                const float l = lrow[x];
                if (l < least_loose) {
                    srow[x] = 0;
                    orow[x] = 0;
                    continue;
                }
                const float dr = rrow[x] - r0, dg = grow[x] - g0;
                const float d2 = dr * dr + dg * dg;
                orow[x] = d2 <= tol_loose2 ? 255 : 0;
                srow[x] = l >= least_strict && d2 <= tol_strict2 ? 255 : 0;
            }
        }
    });
    return {std::move(strict), std::move(loose)};
}

cv::Mat ownPaper(const cv::Mat &pages, const cv::Mat &lit, const Colour &colour) {
    const int rows = pages.rows, cols = pages.cols;
    cv::Mat reach = pages.clone();
    detail::parallelChunks(rows, 16, [&](int begin, int end) {
        const auto reflect = [](int i, int n) {
            return i < 0 ? std::min(1, n - 1) : i < n ? i : std::max(0, n - 2);
        };
        for (int y = begin; y < end; ++y) {
            const int up = reflect(y - 1, rows), down = reflect(y + 1, rows);
            const auto *own = pages.ptr<std::uint8_t>(y), *other = lit.ptr<std::uint8_t>(y);
            auto *out = reach.ptr<std::uint8_t>(y);
            for (int x = 0; x < cols; ++x) {
                if (own[x] || !other[x])
                    continue;
                const int left = reflect(x - 1, cols), right = reflect(x + 1, cols);
                const auto slope = [&](const cv::Mat &channel, float &along, float &across) {
                    const float *a = channel.ptr<float>(up), *b = channel.ptr<float>(y),
                                *c = channel.ptr<float>(down);
                    along = (a[right] + 2.f * b[right] + c[right]) -
                            (a[left] + 2.f * b[left] + c[left]);
                    across = (c[left] + 2.f * c[x] + c[right]) - (a[left] + 2.f * a[x] + a[right]);
                };
                float red_x, red_y, green_x, green_y, sum_x, sum_y;
                slope(colour.red, red_x, red_y);
                slope(colour.green, green_x, green_y);
                slope(colour.sum, sum_x, sum_y);
                const float sum = colour.sum.ptr<float>(y)[x];
                out[x] = red_x * red_x + red_y * red_y + green_x * green_x + green_y * green_y <
                                     .02f * .02f &&
                                 sum_x * sum_x + sum_y * sum_y < .0025f * sum * sum
                             ? 255
                             : 0;
            }
        }
    });
    cv::Mat labels;
    const int count = cv::connectedComponents(reach, labels, 8, CV_32S);
    std::vector<std::uint8_t> reached(count, 0);
    for (int y = 0; y < pages.rows; ++y) {
        const auto *own = pages.ptr<std::uint8_t>(y);
        const int *label = labels.ptr<int>(y);
        for (int x = 0; x < pages.cols; ++x)
            if (own[x])
                reached[label[x]] = 1;
    }
    cv::Mat distance;
    cv::distanceTransform(pages == 0, distance, cv::DIST_L2, 3);
    const float short_way = .08f * cols;
    cv::Mat grown(pages.size(), CV_8U);
    for (int y = 0; y < pages.rows; ++y) {
        const int *label = labels.ptr<int>(y);
        const float *away = distance.ptr<float>(y);
        auto *out = grown.ptr<std::uint8_t>(y);
        for (int x = 0; x < pages.cols; ++x)
            out[x] = label[x] && reached[label[x]] && away[x] <= short_way ? 255 : 0;
    }
    return grown;
}

std::vector<PageFold> verticalFolds(const cv::Mat &image, const cv::Mat &bgr, const cv::Mat &ink,
                                    const cv::Mat &rules, double scale) {
    const int width = image.cols, height = image.rows;
    const double short_side = std::min(width, height);
    const cv::Mat level = paperLevel(image, short_side * .02);
    cv::Mat crisp;
    cv::Mat evidence = foldEvidence(image, level, ink, crisp);
    cv::blur(evidence, evidence, {1, 9});
    cv::blur(crisp, crisp, {1, 9});
    const cv::Mat seams = crisp + sharpEdges(bgr, level, ink);
    const Colour colour = colourOf(bgr);
    const auto [strict_paper, lit_otherwise] = paperMasks(colour, level, ink);
    const cv::Mat pages = ownPaper(strict_paper, lit_otherwise, colour);
    const int beside = std::max(4, static_cast<int>(.01 * width)),
              near = std::max(3, static_cast<int>(.005 * width)),
              far = std::max(near + 4, static_cast<int>(.04 * width));
    cv::Mat own_near(image.size(), CV_8U, cv::Scalar(0));
    cv::Mat both(image.size(), CV_8U, cv::Scalar(0)), shows(image.size(), CV_8U, cv::Scalar(0));
    std::vector<int> own_sum(width + 1), lit_sum(width + 1);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            own_sum[x + 1] = own_sum[x] + (pages.at<std::uint8_t>(y, x) != 0);
            lit_sum[x + 1] = lit_sum[x] + (lit_otherwise.at<std::uint8_t>(y, x) != 0);
        }
        const auto paperIn = [&](const std::vector<int> &sum, int from, int to) {
            from = std::max(0, from);
            to = std::min(width - 1, to);
            return to >= from && 3 * (sum[to + 1] - sum[from]) >= to - from + 1;
        };
        for (int x = near; x < width - near; ++x) {
            const bool own_left = paperIn(own_sum, x - far, x - near),
                       own_right = paperIn(own_sum, x + near, x + far);
            const bool paper = (own_left && paperIn(lit_sum, x + near, x + far)) ||
                               (own_right && paperIn(lit_sum, x - far, x - near));
            own_near.at<std::uint8_t>(y, x) = own_left || own_right;
            both.at<std::uint8_t>(y, x) = paper;
            shows.at<std::uint8_t>(y, x) =
                paper && std::max({evidence.at<float>(y, x - 1), evidence.at<float>(y, x),
                                   evidence.at<float>(y, x + 1)}) >= kShows;
        }
    }
    constexpr int kTilts = 41;
    const double most = std::tan(10. * CV_PI / 180.), middle_row = (height - 1) / 2.;
    const auto tiltOf = [&](int k) { return most * (2. * k / (kTilts - 1) - 1.); };
    std::vector<Candidate> candidates;
    std::vector<std::vector<int>> paper_rows(kTilts, std::vector<int>(width, 0)),
        shown_rows(kTilts, std::vector<int>(width, 0));
    detail::parallelChunks(kTilts, 1, [&](int begin, int end) {
        for (int k = begin; k < end; ++k) {
            const double tilt = tiltOf(k);
            auto &papers = paper_rows[k], &shown = shown_rows[k];
            for (int y = 0; y < height; ++y) {
                const int shift = static_cast<int>(std::lround(tilt * (y - middle_row)));
                const auto *paper = both.ptr<std::uint8_t>(y), *on = shows.ptr<std::uint8_t>(y);
                const int from = std::max(0, -shift), to = std::min(width, width - shift);
                for (int x = from; x < to; ++x) {
                    papers[x] += paper[x + shift];
                    shown[x] += on[x + shift];
                }
            }
        }
    });
    const int frame_margin = std::max(near + 2, static_cast<int>(.004 * width));
    for (int k = 0; k < kTilts; ++k) {
        const double tilt = tiltOf(k);
        for (int x = frame_margin; x < width - frame_margin; ++x) {
            const int papers = paper_rows[k][x];
            if (papers < .3 * height)
                continue;
            const double support = double(shown_rows[k][x]) / papers;
            if (support < .5)
                continue;
            bool peak = true;
            for (int m = std::max(0, x - 2); peak && m <= std::min(width - 1, x + 2); ++m)
                if (m != x && paper_rows[k][m] > 0 &&
                    double(shown_rows[k][m]) / paper_rows[k][m] > support)
                    peak = false;
            if (peak)
                candidates.push_back({double(x), tilt, support});
        }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const auto &a, const auto &b) { return a.support > b.support; });
    std::vector<PageFold> folds;
    std::vector<Candidate> kept;
    const double apart = std::max(6., .015 * width);
    for (const auto &candidate : candidates) {
        if (std::any_of(kept.begin(), kept.end(), [&](const Candidate &other) {
                return std::abs(other.middle - candidate.middle) < apart;
            }))
            continue;
        const auto columnAt = [&](int y) {
            return static_cast<int>(
                std::lround(candidate.middle + candidate.tilt * (y - middle_row)));
        };
        std::vector<int> rows;
        std::vector<std::uint8_t> on;
        for (int y = 0; y < height; ++y) {
            const int x = columnAt(y);
            if (x < 0 || x >= width)
                continue;
            const auto *paper = both.ptr<std::uint8_t>(y);
            if (!paper[x] && !(x > 0 && paper[x - 1]) && !(x + 1 < width && paper[x + 1]))
                continue;
            rows.push_back(y);
            on.push_back(shows.at<std::uint8_t>(y, x));
        }
        const int gap = std::max(4, static_cast<int>(.01 * height));
        std::size_t run_from = 0, run_to = 0;
        for (std::size_t from = 0, to = 0; from < rows.size(); from = to) {
            to = from + 1;
            while (to < rows.size() && rows[to] - rows[to - 1] <= gap)
                ++to;
            if (run_to == 0 || rows[to - 1] - rows[from] > rows[run_to - 1] - rows[run_from]) {
                run_from = from;
                run_to = to;
            }
        }
        rows = std::vector<int>(rows.begin() + run_from, rows.begin() + run_to);
        on = std::vector<std::uint8_t>(on.begin() + run_from, on.begin() + run_to);
        if (rows.size() < 20)
            continue;
        const std::size_t tenth = std::max<std::size_t>(4, rows.size() / 10);
        const int bend = std::max(2, static_cast<int>(.003 * width));
        const auto shareOn = [&](std::size_t from, std::size_t to) {
            int count = 0;
            for (std::size_t i = from; i < to; ++i) {
                const int y = rows[i];
                const int x = columnAt(y);
                bool near_line = on[i] != 0;
                for (int k = std::max(0, x - bend);
                     k <= std::min(width - 1, x + bend) && !near_line; ++k)
                    near_line = shows.at<std::uint8_t>(y, k) != 0;
                count += near_line;
            }
            return to > from ? double(count) / (to - from) : 0.;
        };
        const double first_end = shareOn(0, tenth),
                     last_end = shareOn(rows.size() - tenth, rows.size());
        const auto ownAt = [&](int y) {
            const int x = columnAt(y);
            return x >= 0 && x < width && own_near.at<std::uint8_t>(y, x) != 0;
        };
        int block_first = rows.front(), block_last = rows.back();
        for (int y = block_first - 1, missing = 0; y >= 0 && missing <= gap; --y)
            if (ownAt(y)) {
                block_first = y;
                missing = 0;
            } else {
                ++missing;
            }
        for (int y = block_last + 1, missing = 0; y < height && missing <= gap; ++y)
            if (ownAt(y)) {
                block_last = y;
                missing = 0;
            } else {
                ++missing;
            }
        const double span =
            double(rows.back() - rows.front()) / std::max(1, block_last - block_first);
        const double length = std::max(1, rows.back() - rows.front());
        int longest = 0, run_start = rows.front();
        bool running = false;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (!on[i] && !running) {
                running = true;
                run_start = i ? rows[i - 1] + 1 : rows.front();
            }
            if (on[i] && running) {
                running = false;
                longest = std::max(longest, rows[i] - run_start);
            }
        }
        if (running)
            longest = std::max(longest, rows.back() - run_start + 1);
        const auto first_on = std::find(on.begin(), on.end(), 1),
                   last_on = std::find(on.rbegin(), on.rend(), 1).base();
        const double from_start =
            first_on == on.end() ? 1. : (rows[first_on - on.begin()] - rows.front()) / length;
        const double from_end =
            last_on == on.begin() ? 1. : (rows.back() - rows[last_on - on.begin() - 1]) / length;
        const double longest_gap = longest / length;
        const double middle_support = shareOn(rows.size() / 5, rows.size() - rows.size() / 5);
        const int margin = std::max(4, static_cast<int>(.01 * width));
        std::array<double, 2> side_level{0., 0.};
        for (const int side : {0, 1}) {
            std::vector<float> values;
            for (const int y : rows) {
                const int x = columnAt(y);
                const float *p = image.ptr<float>(y);
                const auto *marked = ink.ptr<std::uint8_t>(y);
                for (int d = margin; d <= 3 * margin; ++d) {
                    const int k = side ? x + d : x - d;
                    if (k >= 0 && k < width && !marked[k])
                        values.push_back(p[k]);
                }
            }
            if (values.empty())
                continue;
            const auto quartile = values.begin() + values.size() * 3 / 4;
            std::nth_element(values.begin(), quartile, values.end());
            side_level[side] = *quartile;
        }
        const int darker = side_level[1] < side_level[0] ? 1 : 0;
        const double side_contrast =
            (side_level[1 - darker] - side_level[darker]) / std::max(1., side_level[1 - darker]);
        const int reach = std::max(6, static_cast<int>(.02 * width));
        const auto inkNear = [&](int y, int k) {
            if (k < 0 || k >= width)
                return false;
            for (int row = std::max(0, y - 2); row <= std::min(height - 1, y + 2); ++row)
                if (ink.at<std::uint8_t>(row, k))
                    return true;
            return false;
        };
        int abutting_rows = 0, middle_rows = 0;
        for (std::size_t i = rows.size() / 5; i < rows.size() - rows.size() / 5; ++i) {
            const int y = rows[i], x = columnAt(y), direction = darker ? 1 : -1;
            ++middle_rows;
            int first = -1;
            for (int d = 2; d <= reach && first < 0; ++d)
                if (inkNear(y, x + direction * d))
                    first = d;
            if (first < 0)
                continue;
            int count = 0;
            for (int d = 0; d < reach; ++d)
                count += inkNear(y, x + direction * (first + d));
            abutting_rows += count >= .4 * reach;
        }
        const double abutting = middle_rows ? double(abutting_rows) / middle_rows : 0.;
        const bool soft = side_contrast >= .03 && middle_support >= .7 && abutting >= .25;
        const bool ends_show = std::min(first_end, last_end) >= .3,
                   may_fade = candidate.support >= .8 && std::max(first_end, last_end) >= .6;
        if ((!ends_show && !may_fade && !soft) || span < .8 || from_start > .15 || from_end > .15 ||
            longest_gap > .25)
            continue;
        const int around = std::max(near + 6, static_cast<int>(.03 * width));
        std::array<double, 2> line_sum{}, around_sum{};
        int around_count = 0;
        for (const int y : rows) {
            const int x = columnAt(y);
            for (const int kind : {0, 1}) {
                const cv::Mat &shown = kind ? crisp : evidence;
                line_sum[kind] +=
                    std::max({shown.at<float>(y, std::max(0, x - 1)), shown.at<float>(y, x),
                              shown.at<float>(y, std::min(width - 1, x + 1))});
            }
            for (int d = near; d <= around; d += 2)
                for (const int k : {x - d, x + d})
                    if (k >= 0 && k < width) {
                        around_sum[0] += evidence.at<float>(y, k);
                        around_sum[1] += crisp.at<float>(y, k);
                        ++around_count;
                    }
        }
        const auto standsOut = [&](int kind) {
            return line_sum[kind] / rows.size() /
                   std::max(1e-6, around_sum[kind] / std::max(1, around_count));
        };
        const double standing = standsOut(0), standing_crisp = standsOut(1);
        if (std::max(standing, standing_crisp) < 2.5)
            continue;
        std::array<int, 2> inked{}, looked{};
        for (const int y : rows) {
            const int x = columnAt(y);
            for (int k = x - margin; k <= x + margin; ++k)
                if (k >= 0 && k < width && std::abs(k - x) > 1) {
                    inked[k > x] +=
                        ink.at<std::uint8_t>(y, k) != 0 || rules.at<std::uint8_t>(y, k) != 0;
                    ++looked[k > x];
                }
        }
        const auto share = [](int part, int whole) { return whole ? double(part) / whole : 0.; };
        const double ink_beside = std::min(share(inked[0], looked[0]), share(inked[1], looked[1]));
        int alike = 0;
        for (const int y : rows) {
            const int x = columnAt(y);
            alike += x - beside >= 0 && x + beside < width &&
                     pages.at<std::uint8_t>(y, x - beside) && pages.at<std::uint8_t>(y, x + beside);
        }
        const double same_light = double(alike) / rows.size();
        const int print_reach = std::max(8, static_cast<int>(.05 * width)),
                  paper_edge = std::max(gap, static_cast<int>(.015 * height));
        std::array<std::vector<std::uint8_t>, 2> printed_on{
            std::vector<std::uint8_t>(rows.size(), 0), std::vector<std::uint8_t>(rows.size(), 0)};
        std::array<int, 2> printed_rows{};
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const int y = rows[i];
            if (y - rows.front() < paper_edge || rows.back() - y < paper_edge)
                continue;
            const int x = columnAt(y);
            for (int k = std::max(0, x - print_reach); k <= std::min(width - 1, x + print_reach);
                 ++k)
                if (std::abs(k - x) > 1 && ink.at<std::uint8_t>(y, k))
                    printed_on[k > x][i] = 1;
            for (const int side : {0, 1})
                printed_rows[side] += printed_on[side][i];
        }
        const auto &printed = printed_on[printed_rows[1] > printed_rows[0]];
        const auto first_print = std::find(printed.begin(), printed.end(), 1) - printed.begin();
        const auto last_print = static_cast<std::ptrdiff_t>(rows.size()) - 1 -
                                (std::find(printed.rbegin(), printed.rend(), 1) - printed.rbegin());
        const int curve = std::max(3, static_cast<int>(.008 * width));
        int margin_rows = 0, margin_shown = 0;
        for (std::size_t i = 0; i < rows.size(); ++i)
            if (static_cast<std::ptrdiff_t>(i) < first_print ||
                static_cast<std::ptrdiff_t>(i) > last_print) {
                ++margin_rows;
                const int y = rows[i];
                const int x = columnAt(y);
                bool near_line = false;
                for (int k = std::max(0, x - curve);
                     k <= std::min(width - 1, x + curve) && !near_line; ++k)
                    near_line = shows.at<std::uint8_t>(y, k) != 0;
                margin_shown += near_line;
            }
        const bool margins = margin_rows >= .04 * rows.size();
        const double in_margins = margins ? double(margin_shown) / margin_rows : 1.;
        int print_crossed = 0, page_print = 0;
        for (const int y : rows) {
            const int x = columnAt(y);
            const auto *marked = ink.ptr<std::uint8_t>(y);
            print_crossed +=
                (x > 0 && marked[x - 1]) || marked[x] || (x + 1 < width && marked[x + 1]);
            for (int d = 1; d <= 3; ++d) {
                const int k = darker ? x - d : x + d;
                if (k >= 0 && k < width && marked[k]) {
                    ++page_print;
                    break;
                }
            }
        }
        const double over_print = double(print_crossed) / rows.size(),
                     over_page_print = double(page_print) / rows.size();
        const bool faint = candidate.support < .8 && (standing < 4.5 || over_print > .065);
        const bool strict = (ends_show || may_fade) && !(!ends_show && same_light >= .5) &&
                            in_margins >= .4 && !faint;
        const bool soft_only = !strict && soft && over_page_print <= .065;
        if (!strict && !soft_only)
            continue;

        const auto path = seamBeside(soft_only ? evidence : seams, candidate, rows.front(),
                                     rows.back(), std::max(3, static_cast<int>(.008 * width)));
        int crossings = 0;
        for (const int y : rows) {
            const auto *marked = ink.ptr<std::uint8_t>(y);
            const int x = std::clamp(path[y], 0, width - 1);
            const auto inkIn = [&](int from, int to) {
                return std::any_of(marked + std::max(0, from), marked + std::min(width, to + 1),
                                   [](std::uint8_t mark) { return mark != 0; });
            };
            crossings += inkIn(x - 2, x - 1) && inkIn(x + 1, x + 2);
        }
        const double print_across = double(crossings) / rows.size();
        const bool paper_changes = side_contrast >= .15 || same_light <= .2;
        if (ink_beside > .04 &&
            !(paper_changes && print_across <= std::max(.04, .25 * side_contrast)))
            continue;
        kept.push_back(candidate);
        PageFold fold;
        fold.support = candidate.support;
        for (int y = 0; y < height; y += 8)
            fold.points.push_back(cv::Point2d(path[y] + .5, y + .5) / scale);
        fold.points.push_back(cv::Point2d(path[height - 1] + .5, height - .5) / scale);
        fold.diagnostics = {{"support", candidate.support},
                            {"first_end", first_end},
                            {"last_end", last_end},
                            {"longest_gap", longest_gap},
                            {"standing_out", standing},
                            {"standing_out_crisp", standing_crisp},
                            {"ink_beside", ink_beside},
                            {"print_across", print_across},
                            {"over_print", over_print},
                            {"same_light", same_light},
                            {"in_margins", in_margins},
                            {"margin_share", double(margin_rows) / rows.size()},
                            {"from_start", from_start},
                            {"from_end", from_end},
                            {"paper_span", span},
                            {"soft", soft_only},
                            {"middle_support", middle_support},
                            {"side_contrast", side_contrast},
                            {"abutting_print", abutting},
                            {"darker_side", darker ? 1 : -1},
                            {"tilt_degrees", std::atan(candidate.tilt) * 180. / CV_PI},
                            {"paper_rows", {rows.front() / scale, (rows.back() + 1) / scale}}};
        folds.push_back(std::move(fold));
    }
    return folds;
}

double columnAt(const PageFold &fold, double y) {
    const auto &points = fold.points;
    const auto after =
        std::lower_bound(points.begin() + 1, points.end() - 1, y,
                         [](cv::Point2d point, double row) { return point.y < row; });
    const auto &a = *(after - 1), &b = *after;
    return b.y == a.y ? a.x : a.x + (b.x - a.x) * (y - a.y) / (b.y - a.y);
}

cv::Mat printBeside(const cv::Mat &marks, cv::Range columns, double thin = .0012) {
    cv::Mat print = marks.colRange(columns).clone(), labels, stats, centroids;
    const int count = cv::connectedComponentsWithStats(print, labels, stats, centroids);
    std::vector<std::uint8_t> crease(count, 0);
    for (int i = 1; i < count; ++i) {
        const int height = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        crease[i] = height >= .02 * marks.rows &&
                    stats.at<int>(i, cv::CC_STAT_AREA) <= thin * marks.cols * height;
    }
    for (int y = 0; y < print.rows; ++y) {
        auto *pixel = print.ptr<std::uint8_t>(y);
        const int *label = labels.ptr<int>(y);
        for (int x = 0; x < print.cols; ++x)
            if (crease[label[x]])
                pixel[x] = 0;
    }
    return print;
}

cv::Mat printMarksClosed(const cv::Mat &gray, int stroke, cv::Mat *closed_out = nullptr) {
    cv::Mat closed;
    detail::morphologyEx(gray, closed, cv::MORPH_CLOSE,
                         cv::getStructuringElement(cv::MORPH_RECT, {stroke, stroke}));
    cv::Mat marks(gray.size(), CV_8U);
    detail::parallelChunks(gray.rows, 32, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *g = gray.ptr<std::uint8_t>(y);
            const auto *c = closed.ptr<std::uint8_t>(y);
            auto *out = marks.ptr<std::uint8_t>(y);
            for (int x = 0; x < gray.cols; ++x)
                out[x] = 5 * int(g[x]) < 3 * int(c[x]) ? 255 : 0;
        }
    });
    if (closed_out)
        *closed_out = std::move(closed);
    return marks;
}

void clearPrint(PageFold &fold, const cv::Mat &marks) {
    if (fold.points.size() < 2)
        return;
    const int width = marks.cols, height = marks.rows;
    const int reach = std::max(4, static_cast<int>(.025 * width)),
              clearance = std::max(2, static_cast<int>(.0025 * width)),
              paper_edge = static_cast<int>(.06 * height);
    constexpr double kRowsPerPixel = .5;
    const auto on_paper =
        fold.diagnostics.value("paper_rows", std::array<double, 2>{0., 1. * height});
    const cv::Range rows(std::clamp(static_cast<int>(on_paper[0]) + paper_edge, 0, height),
                         std::clamp(static_cast<int>(on_paper[1]) - paper_edge, 0, height));
    if (rows.size() < 1)
        return;
    std::vector<int> path(height);
    for (int y = 0; y < height; ++y)
        path[y] = static_cast<int>(std::floor(columnAt(fold, y + .5)));
    const auto [least, most] = std::minmax_element(path.begin(), path.end());
    const int swing = reach + clearance + 1;
    const cv::Range columns(std::clamp(*least - swing, 0, width),
                            std::clamp(*most + swing + 1, 0, width));
    if (columns.size() < 1)
        return;
    cv::Mat print = printBeside(marks, columns), labels, stats, centroids, near;
    const int count = cv::connectedComponentsWithStats(print, labels, stats, centroids);
    const int beside = std::max(2, static_cast<int>(.0006 * width));
    std::vector<int> along(count, 0), seen(count, -1);
    for (int y = 0; y < height; ++y) {
        const int *label = labels.ptr<int>(y);
        for (int x = std::max(0, path[y] - beside - columns.start);
             x <= std::min(labels.cols - 1, path[y] + beside - columns.start); ++x)
            if (label[x] && seen[label[x]] != y) {
                seen[label[x]] = y;
                ++along[label[x]];
            }
    }
    std::vector<std::uint8_t> shadow(count, 0);
    for (int i = 1; i < count; ++i) {
        const int tall = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        shadow[i] = tall >= .02 * height && along[i] >= .7 * tall;
    }
    for (int y = 0; y < height; ++y) {
        auto *pixel = print.ptr<std::uint8_t>(y);
        const int *label = labels.ptr<int>(y);
        for (int x = 0; x < print.cols; ++x)
            if (shadow[label[x]])
                pixel[x] = 0;
    }
    const int letter_space = std::max(1, clearance / 2);
    const cv::Mat span = cv::Mat::ones(1, letter_space + 1, CV_8U);
    cv::Mat before, after;
    cv::dilate(print, before, span, {letter_space, 0});
    cv::dilate(print, after, span, {0, 0});
    cv::bitwise_and(before, after, near);
    const auto cutAt = [&](int shift) {
        int cut = 0;
        for (int y = rows.start; y < rows.end; ++y) {
            const int x = path[y] + shift - columns.start;
            cut += x >= 0 && x < near.cols && near.at<std::uint8_t>(y, x);
        }
        return cut;
    };
    double least_cost = std::numeric_limits<double>::infinity();
    int aside = 0, least_cut = 0;
    for (int shift = -reach; shift <= reach; ++shift) {
        const int cut = cutAt(shift);
        const double cost = cut + kRowsPerPixel * std::abs(shift);
        if (cost < least_cost) {
            least_cost = cost;
            least_cut = cut;
            aside = shift;
        }
    }
    if (!aside)
        return;
    const int away = aside < 0 ? -1 : 1;
    for (int step = 0; step < clearance / 2 && cutAt(aside + away) <= least_cut; ++step)
        aside += away;
    for (auto &point : fold.points)
        point.x += aside;
    fold.diagnostics["moved_off_print"] = aside;
}
} // namespace

double PageFold::offset(cv::Point2d point) const {
    if (points.size() < 2)
        return 0.;
    const auto along = [&](cv::Point2d p) { return vertical ? p.y : p.x; };
    const auto across = [&](cv::Point2d p) { return vertical ? p.x : p.y; };
    const double at = along(point);
    std::size_t next = 1;
    if (points.size() > 8) {
        auto it = std::lower_bound(points.begin() + 1, points.end() - 1, at,
                                   [&](cv::Point2d p, double v) { return along(p) < v; });
        next = static_cast<std::size_t>(it - points.begin());
    } else {
        while (next + 1 < points.size() && along(points[next]) < at)
            ++next;
    }
    const auto &a = points[next - 1], &b = points[next];
    const double run = along(b) - along(a);
    const double t = std::abs(run) > 1e-9 ? (at - along(a)) / run : 0.;
    return across(point) - (across(a) + (across(b) - across(a)) * t);
}

detail::FoldPrintRelation detail::measureFoldPrint(const PageFold &fold,
                                                   const std::vector<cv::Point> &print,
                                                   double clearance) {
    FoldPrintRelation result;
    if (fold.points.size() < 2 ||
        !std::all_of(fold.points.begin(), fold.points.end(), [](cv::Point2d point) {
            return std::isfinite(point.x) && std::isfinite(point.y);
        }))
        return result;
    result.valid_geometry = true;
    for (const auto &point : print) {
        const double offset = fold.offset(cv::Point2d(point));
        result.least = std::min(result.least, offset);
        result.most = std::max(result.most, offset);
    }
    auto &share = result.shares;
    if (print.size() >= 3) {
        const cv::Rect box = cv::boundingRect(print);
        for (int i = 0; i < 64; ++i)
            for (int j = 0; j < 64; ++j) {
                const cv::Point2d point(box.x + (j + .5) * box.width / 64.,
                                        box.y + (i + .5) * box.height / 64.);
                if (cv::pointPolygonTest(print, point, false) > 0)
                    share[fold.offset(point) > 0] += 1.;
            }
        const double total = share[0] + share[1];
        if (total > 0)
            share = {share[0] / total, share[1] / total};
    }
    const double least = result.least, most = result.most;
    const bool bounds = print.size() >= 3 && (most < -clearance || least > clearance ||
                                              (share[0] >= .8 && most > clearance) ||
                                              (share[1] >= .8 && least < -clearance));
    if (bounds) {
        const bool page_left = most < -clearance || (least <= clearance && share[0] >= .8);
        result.page_side = page_left ? -1 : 1;
    }
    return result;
}

nlohmann::json detail::foldPrintDiagnostics(const PageFold &fold,
                                            const FoldPrintRelation &relation) {
    if (!relation.valid_geometry)
        return {{"points", fold.points.size()},
                {"bounds_page", false},
                {"reason", "incomplete or nonfinite fold geometry"}};
    return {{"points", fold.points.size()},
            {"x", fold.points[fold.points.size() / 2].x},
            {"support", fold.support},
            {"print_offsets", {relation.least, relation.most}},
            {"print_shares", {relation.shares[0], relation.shares[1]}},
            {"bounds_page", relation.page_side != 0}};
}

std::vector<BoundingFold> foldsBoundingPrint(const std::vector<PageFold> &folds,
                                             const std::vector<cv::Point> &print, double clearance,
                                             nlohmann::json *diagnostics) {
    std::vector<BoundingFold> bounding;
    if (diagnostics)
        *diagnostics = json::array();
    for (const auto &fold : folds) {
        const auto relation = detail::measureFoldPrint(fold, print, clearance);
        const auto measured = detail::foldPrintDiagnostics(fold, relation);
        if (diagnostics)
            diagnostics->push_back(measured);
        if (relation.page_side)
            bounding.push_back({fold, relation.page_side, measured});
    }
    return bounding;
}

std::vector<cv::Point> beyondFold(const BoundingFold &bound, cv::Size size, double scale) {
    if (!bound.fold.vertical) {
        auto region = beyondFold({detail::transposed(bound.fold), bound.page_side, {}},
                                 {size.height, size.width}, scale);
        for (auto &point : region)
            std::swap(point.x, point.y);
        return region;
    }
    const double beyond = bound.page_side < 0 ? size.width + 10. : -10.;
    std::vector<cv::Point> region{{cvRound(beyond), -10}};
    for (const auto &point : bound.fold.points)
        region.emplace_back(cvRound(point.x * scale), cvRound(point.y * scale));
    region.emplace_back(region.back().x, size.height + 10);
    region.emplace_back(cvRound(beyond), size.height + 10);
    region.insert(region.begin() + 1, {region[1].x, -10});
    return region;
}

PageFold meetingBetweenPrint(const cv::Mat &gray, double column) {
    const int width = gray.cols, height = gray.rows;
    const int reach = static_cast<int>(.04 * width),
              clearance = std::max(2, static_cast<int>(.0025 * width));
    const cv::Range columns(std::clamp(static_cast<int>(column) - 2 * reach, 0, width),
                            std::clamp(static_cast<int>(column) + 2 * reach + 1, 0, width)),
        rows(static_cast<int>(.08 * height), static_cast<int>(.92 * height));
    PageFold line;
    line.points = {{column, 0.}, {column, double(height)}};
    if (gray.type() != CV_8UC1 || columns.size() < 2 || rows.size() < 2)
        return line;
    const int stroke = std::max(7, static_cast<int>(std::min(width, height) * .005)) | 1;
    const int pad = std::max(stroke, reach + clearance + 1);
    const cv::Range band(std::clamp(columns.start - pad, 0, width),
                         std::clamp(columns.end + pad, 0, width));
    cv::Mat closed_band;
    const cv::Mat band_gray = gray.colRange(band).clone();
    const cv::Mat band_marks = printMarksClosed(band_gray, stroke, &closed_band);
    const cv::Range local_cols(columns.start - band.start, columns.end - band.start);
    cv::Mat level_cols;
    closed_band.colRange(local_cols).convertTo(level_cols, CV_32F);
    const cv::Mat print = printBeside(band_marks, local_cols, .0025);
    cv::Mat near, around, smooth, edges;
    cv::dilate(print, near, cv::Mat::ones(1, 5, CV_8U));
    cv::dilate(print, around, cv::Mat::ones(1, 6 * clearance + 1, CV_8U));
    cv::GaussianBlur(gray.colRange(columns), smooth, {0, 0}, .4 * clearance);
    cv::Sobel(smooth, edges, CV_32F, 1, 0, 3, 1. / 8);
    constexpr float kSharp = .03f;
    edges = cv::min(cv::abs(edges) / cv::max(level_cols, 20.), kSharp) / kSharp;
    edges.setTo(0., near);
    constexpr int kTilts = 16, kRowStep = 4;
    constexpr double kCut = 50., kRoomy = .15;
    const double steepest = std::tan(4. * CV_PI / 180.), middle_row = (height - 1) / 2.;
    int cut_upright = 0;
    for (int y = rows.start; y < rows.end; y += kRowStep)
        cut_upright += near.at<std::uint8_t>(y, static_cast<int>(column) - columns.start) != 0;
    if (cut_upright * kRowStep <= .01 * rows.size())
        return line;
    double best = -std::numeric_limits<double>::infinity();
    for (int k = -kTilts; k <= kTilts; ++k) {
        const double tilt = steepest * k / kTilts;
        for (int shift = -reach; shift <= reach; shift += 2) {
            int cut = 0, roomy = 0, seen = 0;
            double sharp = 0.;
            for (int y = rows.start; y < rows.end; y += kRowStep) {
                const int x =
                    static_cast<int>(column + shift + tilt * (y - middle_row)) - columns.start;
                if (x < 0 || x >= near.cols)
                    continue;
                ++seen;
                cut += near.at<std::uint8_t>(y, x) != 0;
                roomy += !around.at<std::uint8_t>(y, x);
                sharp += edges.at<float>(y, x);
            }
            if (seen < rows.size() / kRowStep)
                continue;
            const double score = (sharp + kRoomy * roomy - kCut * cut) / seen;
            if (score > best) {
                best = score;
                line.points = {{column + shift - tilt * middle_row, 0.},
                               {column + shift + tilt * (height - middle_row), double(height)}};
            }
        }
    }
    for (auto &pt : line.points)
        pt.x -= band.start;
    clearPrint(line, band_marks);
    for (auto &pt : line.points)
        pt.x += band.start;
    return line;
}

std::vector<PageFold> findPageFolds(const cv::Mat &bgr) {
    if (bgr.empty() || bgr.type() != CV_8UC3)
        return {};
    cv::Mat gray;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    const double scale = std::min(1., double(kWorkingSize) / std::max(gray.cols, gray.rows));
    if (cvRound(gray.cols * scale) < 64 || cvRound(gray.rows * scale) < 64)
        return {};
    cv::Mat small, small_bgr;
    detail::resizeArea(gray, small, {}, scale);
    detail::resizeArea(bgr, small_bgr, small.size());
    if (std::min(small.cols, small.rows) < 64)
        return {};
    const int stroke = std::max(7, static_cast<int>(std::min(gray.cols, gray.rows) * .005)) | 1;
    const cv::Mat print = printMarksClosed(gray, stroke);
    cv::Mat ink_u8, ink;
    detail::resizeArea(print, ink_u8, small.size());
    ink = ink_u8 > 25;
    cv::Mat above, below;
    cv::Mat up_kernel = cv::Mat::zeros(4, 1, CV_8U), down_kernel = cv::Mat::zeros(4, 1, CV_8U);
    up_kernel.rowRange(0, 3).setTo(1);
    down_kernel.rowRange(1, 4).setTo(1);
    cv::dilate(gray, above, up_kernel, {0, 3});
    cv::dilate(gray, below, down_kernel, {0, 0});
    cv::Mat ruled(gray.size(), CV_8U);
    detail::parallelChunks(gray.rows, 32, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *g = gray.ptr<std::uint8_t>(y);
            const auto *a = above.ptr<std::uint8_t>(y);
            const auto *b = below.ptr<std::uint8_t>(y);
            auto *r = ruled.ptr<std::uint8_t>(y);
            for (int x = 0; x < gray.cols; ++x)
                r[x] = 100 * int(g[x]) < 88 * std::min<int>(a[x], b[x]) ? 255 : 0;
        }
    });
    above.release();
    below.release();
    const int run = std::max(7, static_cast<int>(.003 * gray.cols));
    detail::morphologyEx(ruled, ruled, cv::MORPH_OPEN, cv::Mat::ones(1, run, CV_8U));
    cv::Mat rules_u8, rules;
    detail::resizeArea(ruled, rules_u8, small.size());
    ruled.release();
    rules = rules_u8 > 25;
    small.convertTo(small, CV_32F);
    cv::GaussianBlur(small, small, {0, 0}, .7);
    auto folds = verticalFolds(small, small_bgr, ink, rules, scale);
    for (auto &fold : folds) {
        const double across = columnAt(fold, gray.rows / 2.) / gray.cols;
        if (across >= .32 && across <= .68)
            clearPrint(fold, print);
    }
    return folds;
}
} // namespace dewarper
