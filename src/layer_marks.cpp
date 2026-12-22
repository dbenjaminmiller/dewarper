#include "gpu_analysis.hpp"
#include "connected_components.hpp"
#include "crop_mark_evidence.hpp"
#include "layer_marks.hpp"
#include "layer_stamps.hpp"
#include "linear_light.hpp"
#include "parallel.hpp"
#include "pipeline_internal.hpp"
#include "statistics.hpp"
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace dewarper::detail {
namespace {
using json = nlohmann::json;

cv::Mat disc(double radius) {
    const int r = std::max(1, static_cast<int>(std::lround(radius)));
    return cv::getStructuringElement(cv::MORPH_ELLIPSE, {2 * r + 1, 2 * r + 1});
}

cv::Mat paperAverage(const cv::Mat &light, const cv::Mat &smoothed, const cv::Mat &page,
                     const cv::Mat &interiors, double resolution) {
    const double long_side = std::max(light.cols, light.rows);
    constexpr double kShrink = .25;
    cv::Mat small, coarse;
    cv::resize(light, small, {}, kShrink, kShrink, cv::INTER_AREA);
    const int size = std::max(3, static_cast<int>(std::lround(long_side * .02 * kShrink)) | 1);
    detail::morphologyEx(small, small, cv::MORPH_CLOSE,
                         cv::getStructuringElement(cv::MORPH_ELLIPSE, {size, size}));
    cv::blur(small, small, {3, 3});
    cv::resize(small, coarse, light.size(), 0, 0, cv::INTER_LINEAR);
    small.release();
    cv::Mat luminance = luminanceOf(smoothed);
    cv::Mat fine;
    const int fine_size = static_cast<int>(std::lround(20 * resolution)) | 1;
    detail::morphologyEx(luminance, fine, cv::MORPH_CLOSE,
                         cv::getStructuringElement(cv::MORPH_RECT, {fine_size, fine_size}));
    const int fine_blur = static_cast<int>(std::lround(5 * resolution)) | 1;
    cv::blur(fine, fine, {fine_blur, fine_blur});
    cv::Mat coarse_luminance = luminanceOf(coarse);
    cv::Mat usable(light.size(), CV_8U), dark(light.size(), CV_8U);
    parallelChunks(light.rows, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *l = luminance.ptr<float>(y), *f = fine.ptr<float>(y),
                       *c = coarse_luminance.ptr<float>(y);
            const auto *inside = page.ptr<std::uint8_t>(y);
            auto *w = usable.ptr<std::uint8_t>(y);
            auto *k = dark.ptr<std::uint8_t>(y);
            for (int x = 0; x < light.cols; ++x) {
                const float darkness = 1.f - l[x] / std::max(1e-4f, std::min(f[x], c[x]));
                w[x] = inside[x] && darkness < .12f;
                k[x] = darkness > .4f ? 255 : 0;
            }
        }
    });
    luminance.release();
    coarse_luminance.release();
    detail::dilate(dark, dark, disc(3 * resolution));
    usable.setTo(0, dark);
    dark.release();
    const double radius = 8 * resolution;
    const auto limit = [](cv::Vec3f &value, float maximum) {
        const float lum =
            value[0] * kLuminance[0] + value[1] * kLuminance[1] + value[2] * kLuminance[2];
        if (lum > maximum && lum > 0)
            value *= maximum / lum;
    };
    const int padding = static_cast<int>(std::ceil(8 * radius)) + 2;
    cv::Rect area = cv::boundingRect(usable);
    area = (area + cv::Size(2 * padding, 2 * padding) - cv::Point(padding, padding)) &
           cv::Rect({}, light.size());
    cv::Mat sum(area.size(), CV_32FC3), weights(area.size(), CV_32F);
    const auto average = [&](bool interior) {
        parallelChunks(area.height, 64, [&](int begin, int end) {
            for (int i = begin; i < end; ++i) {
                const int y = area.y + i;
                const auto *valid = usable.ptr<std::uint8_t>(y) + area.x,
                           *within = interiors.ptr<std::uint8_t>(y) + area.x;
                const auto *src = smoothed.ptr<cv::Vec3f>(y) + area.x;
                auto *w = weights.ptr<float>(i);
                auto *p = sum.ptr<cv::Vec3f>(i);
                for (int x = 0; x < area.width; ++x) {
                    w[x] = valid[x] && (within[x] != 0) == interior ? 1.f : 0.f;
                    p[x] = src[x] * w[x];
                }
            }
        });
        detail::gaussianBlur(sum, sum, {0, 0}, radius);
        detail::gaussianBlur(weights, weights, {0, 0}, radius);
        parallelChunks(light.rows, 64, [&](int begin, int end) {
            for (int y = begin; y < end; ++y) {
                const auto *within = interiors.ptr<std::uint8_t>(y);
                const auto *f = fine.ptr<float>(y);
                auto *out = coarse.ptr<cv::Vec3f>(y);
                if (y >= area.y && y < area.y + area.height) {
                    const auto *w = weights.ptr<float>(y - area.y);
                    const auto *p = sum.ptr<cv::Vec3f>(y - area.y);
                    for (int i = 0; i < area.width; ++i) {
                        const int x = area.x + i;
                        if (w[i] > .05f && (!interior || within[x])) {
                            out[x] = p[i] / w[i];
                            if (interior)
                                limit(out[x], f[x]);
                        }
                    }
                }
                if (!interior)
                    for (int x = 0; x < light.cols; ++x)
                        limit(out[x], f[x]);
            }
        });
    };
    average(false);
    if (cv::countNonZero(interiors))
        average(true);
    return coarse;
}

cv::Mat edgeStrength(const cv::Mat &raw) {
    cv::Mat gx, gy;
    cv::Sobel(raw, gx, CV_32F, 1, 0, 3, 1. / 8);
    cv::Sobel(raw, gy, CV_32F, 0, 1, 3, 1. / 8);
    cv::magnitude(gx, gy, gx);
    return gx;
}

double blurSigma(const cv::Mat &darkness, const cv::Mat &gradient, double resolution) {
    cv::Mat high, low, peak;
    const int reach = 2 * std::max(3, static_cast<int>(std::lround(3 * resolution))) + 1;
    const cv::Mat square = cv::Mat::ones(reach, reach, CV_8U);
    detail::dilate(darkness, high, square);
    detail::erode(darkness, low, square);
    detail::dilate(gradient, peak, cv::Mat::ones(3, 3, CV_8U));
    std::vector<std::vector<double>> found(static_cast<std::size_t>(darkness.rows));
    parallelChunks(darkness.rows, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *h = high.ptr<float>(y), *l = low.ptr<float>(y), *g = gradient.ptr<float>(y),
                       *p = peak.ptr<float>(y);
            auto &row = found[static_cast<std::size_t>(y)];
            for (int x = 0; x < darkness.cols; ++x) {
                const double step = h[x] - l[x];
                if (step > .6 && g[x] > .08 && g[x] >= p[x] - 1e-6f)
                    row.push_back(step / (g[x] * std::sqrt(2 * CV_PI)));
            }
        }
    });
    std::vector<double> sigmas;
    for (const auto &row : found)
        sigmas.insert(sigmas.end(), row.begin(), row.end());
    return sigmas.size() > 100 ? clampedRankQuantileOrNaN(std::move(sigmas), .5) : 1.;
}

cv::Mat textureNoise(const cv::Mat &signed_darkness, double resolution) {
    const int block = std::max(16, static_cast<int>(std::lround(64 * resolution)));
    const int rows = (signed_darkness.rows + block - 1) / block,
              columns = (signed_darkness.cols + block - 1) / block;
    cv::Mat noise(rows, columns, CV_32F);
    parallelChunks(rows, 1, [&](int begin, int end) {
        std::vector<float> values;
        for (int by = begin; by < end; ++by)
            for (int bx = 0; bx < columns; ++bx) {
                const cv::Rect area = cv::Rect(bx * block, by * block, block, block) &
                                      cv::Rect({}, signed_darkness.size());
                values.clear();
                for (int y = area.y; y < area.y + area.height; ++y) {
                    const auto *row = signed_darkness.ptr<float>(y);
                    for (int x = area.x; x < area.x + area.width; ++x)
                        if (std::abs(row[x]) < .1f)
                            values.push_back(row[x]);
                }
                float spread = .02f;
                if (values.size() > 200) {
                    auto middle = values.begin() + values.size() / 2;
                    std::nth_element(values.begin(), middle, values.end());
                    const float median = *middle;
                    for (auto &value : values)
                        value = std::abs(value - median);
                    std::nth_element(values.begin(), middle, values.end());
                    spread = 1.4826f * *middle;
                }
                noise.at<float>(by, bx) = spread;
            }
    });
    cv::GaussianBlur(noise, noise, {0, 0}, 1.);
    cv::Mat full;
    cv::resize(noise, full, signed_darkness.size(), 0, 0, cv::INTER_LINEAR);
    return full;
}

cv::Mat enclosed(const cv::Mat &loose, const cv::Mat &printed) {
    cv::Mat labels, stats, centroids, rim, inner;
    const int count = detail::connectedComponentsWithStats(loose, labels, stats, centroids, 8);
    detail::dilate(printed, rim, cv::Mat::ones(3, 3, CV_8U));
    detail::erode(loose, inner, cv::Mat::ones(3, 3, CV_8U));
    std::vector<int> edge(count, 0), held(count, 0);
    for (int y = 0; y < loose.rows; ++y) {
        const auto *label = labels.ptr<int>(y);
        const auto *r = rim.ptr<std::uint8_t>(y), *i = inner.ptr<std::uint8_t>(y);
        for (int x = 0; x < loose.cols; ++x)
            if (label[x] && !i[x]) {
                ++edge[label[x]];
                held[label[x]] += r[x] != 0;
            }
    }
    std::vector<std::uint8_t> keep(count, 0);
    for (int label = 1; label < count; ++label)
        keep[label] = held[label] >= .6 * edge[label] ? 255 : 0;
    cv::Mat out(loose.size(), CV_8U);
    parallelChunks(loose.rows, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *label = labels.ptr<int>(y);
            auto *o = out.ptr<std::uint8_t>(y);
            for (int x = 0; x < loose.cols; ++x)
                o[x] = keep[label[x]];
        }
    });
    return out;
}

cv::Mat reconstruct(const cv::Mat &mask, const cv::Mat &seeds) {
    cv::Mat labels, stats, centroids;
    const int count = detail::connectedComponentsWithStats(mask, labels, stats, centroids, 8);
    std::vector<std::uint8_t> keep(count, 0);
    for (int y = 0; y < mask.rows; ++y) {
        const auto *label = labels.ptr<int>(y);
        const auto *seed = seeds.ptr<std::uint8_t>(y);
        for (int x = 0; x < mask.cols; ++x)
            if (seed[x] && label[x])
                keep[label[x]] = 1;
    }
    cv::Mat out(mask.size(), CV_8U);
    parallelChunks(mask.rows, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *label = labels.ptr<int>(y);
            auto *o = out.ptr<std::uint8_t>(y);
            for (int x = 0; x < mask.cols; ++x)
                o[x] = keep[label[x]] ? 255 : 0;
        }
    });
    return out;
}

cv::Mat verticalRules(const cv::Mat &bgr, const PageResult &fit, double resolution) {
    cv::Mat ruled = cv::Mat::zeros(bgr.size(), CV_8U);
    if (fit.staves.empty())
        return ruled;
    cv::Mat gray;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    const int thickness = std::max(2, static_cast<int>(std::lround(2 * resolution)));
    for (const auto &rule : detectVerticalRules(gray, fit.staves)) {
        std::vector<cv::Point> points;
        for (const auto &point : rule.points)
            points.emplace_back(cvRound(point.x), cvRound(point.y));
        if (points.size() >= 2)
            cv::polylines(ruled, points, false, 255, thickness, cv::LINE_8);
    }
    return ruled;
}

cv::Mat staffLines(const PageResult &fit, cv::Size size) {
    cv::Mat lines = cv::Mat::zeros(size, CV_32S);
    int number = 0;
    for (const auto &staff : fit.staves) {
        const double spacing = staff.spacing();
        const int thickness = std::max(2, static_cast<int>(std::lround(spacing * .15)));
        for (int k = 0; k < 5; ++k) {
            ++number;
            std::vector<cv::Point> points;
            for (std::size_t column = 0; column < staff.x.size(); ++column)
                if (std::isfinite(staff.y[column][k]))
                    points.emplace_back(cvRound(staff.x[column]), cvRound(staff.y[column][k]));
            if (points.size() >= 2)
                cv::polylines(lines, points, false, number, thickness, cv::LINE_8);
        }
    }
    return lines;
}

cv::Mat staffInteriors(const PageResult &fit, cv::Size size) {
    cv::Mat interiors = cv::Mat::zeros(size, CV_8U);
    for (const auto &staff : fit.staves) {
        std::vector<cv::Point> top, bottom;
        for (std::size_t column = 0; column < staff.x.size(); ++column)
            if (std::isfinite(staff.y[column][0]) && std::isfinite(staff.y[column][4])) {
                top.emplace_back(cvRound(staff.x[column]), cvRound(staff.y[column][0]));
                bottom.emplace_back(cvRound(staff.x[column]), cvRound(staff.y[column][4]));
            }
        if (top.size() < 2)
            continue;
        std::vector<cv::Point> outline(top.begin(), top.end());
        outline.insert(outline.end(), bottom.rbegin(), bottom.rend());
        cv::fillPoly(interiors, std::vector<std::vector<cv::Point>>{outline}, 255);
    }
    return interiors;
}

void keepPrintUnderInk(cv::Mat &unlike, const cv::Mat &marks, const cv::Mat &grey_density,
                       const cv::Mat &colour_density, double print_under, double resolution) {
    const cv::Size size = unlike.size();
    cv::Mat labels, stats, centroids;
    detail::morphologyEx(unlike, labels, cv::MORPH_CLOSE, disc(2 * resolution));
    const int count =
        detail::connectedComponentsWithStats(labels & marks, labels, stats, centroids, 8);
    std::vector<int> start(count + 1, 0);
    const auto samples = [&](const auto &take) {
        for (int y = 0; y < size.height; ++y) {
            const auto *label = labels.ptr<int>(y);
            const auto *u = unlike.ptr<std::uint8_t>(y);
            const auto *gd = grey_density.ptr<float>(y), *od = colour_density.ptr<float>(y);
            for (int x = 0; x < size.width; ++x)
                if (u[x] && od[x] >= .05f)
                    take(label[x], gd[x] / od[x]);
        }
    };
    samples([&](int label, float) { ++start[label + 1]; });
    for (int label = 0; label < count; ++label)
        start[label + 1] += start[label];
    std::vector<float> carried(start[count]);
    std::vector<int> filled(start.begin(), start.end() - 1);
    samples([&](int label, float value) { carried[filled[label]++] = value; });
    std::vector<float> share(count, std::numeric_limits<float>::infinity());
    for (int label = 1; label < count; ++label)
        if (start[label + 1] - start[label] >= 10) {
            const auto first = carried.begin() + start[label],
                       last = carried.begin() + start[label + 1];
            const auto fifth = first + (last - first) / 5;
            std::nth_element(first, fifth, last);
            share[label] = *fifth;
        }
    const float under = static_cast<float>(print_under);
    parallelChunks(size.height, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *label = labels.ptr<int>(y);
            const auto *gd = grey_density.ptr<float>(y), *od = colour_density.ptr<float>(y);
            auto *u = unlike.ptr<std::uint8_t>(y);
            for (int x = 0; x < size.width; ++x)
                if (u[x] && gd[x] - share[label[x]] * od[x] >= under)
                    u[x] = 0;
        }
    });
}

std::vector<int> frameRuns(const cv::Mat &labels, int count) {
    std::vector<int> longest(count, 0);
    const auto walk = [&](int length, const auto &label_at) {
        std::vector<int> first(count, -1), last(count, -1), touching(count, 0);
        for (int i = 0; i < length; ++i)
            if (const int label = label_at(i)) {
                if (first[label] < 0)
                    first[label] = i;
                last[label] = i;
                ++touching[label];
            }
        for (int label = 1; label < count; ++label)
            if (touching[label] * 2 >= last[label] - first[label] + 1)
                longest[label] = std::max(longest[label], last[label] - first[label] + 1);
    };
    const int width = labels.cols, height = labels.rows;
    walk(width, [&](int i) { return labels.at<int>(0, i); });
    walk(width, [&](int i) { return labels.at<int>(height - 1, i); });
    walk(height, [&](int i) { return labels.at<int>(i, 0); });
    walk(height, [&](int i) { return labels.at<int>(i, width - 1); });
    return longest;
}

cv::Mat graphiteMarks(const cv::Mat &marks, const cv::Mat &unlike, const cv::Mat &vivid,
                      const cv::Mat &line_numbers, const cv::Mat &cores,
                      const cv::Mat &near_outline, const cv::Mat &ridge, const cv::Mat &half_width,
                      const cv::Mat &darkness, const cv::Mat &colour_darkness,
                      const cv::Mat &hue_blue, double ink, double caution, double resolution) {
    const cv::Size size = marks.size();
    cv::Mat graphite = cv::Mat::zeros(size, CV_8U);
    const cv::Mat lines = (line_numbers > 0) & marks;
    const cv::Mat inky = marks & (darkness >= static_cast<float>(.8 * ink));
    const cv::Mat inky_cores = reconstruct(cores, cores & inky);
    constexpr int kBins = 20;
    const auto bin_of = [](float shade) {
        return std::clamp(static_cast<int>(shade * kBins), 0, kBins - 1);
    };
    std::array<std::vector<double>, kBins> reference;
    for (int y = 0; y < size.height; ++y) {
        const auto *r = ridge.ptr<std::uint8_t>(y), *l = lines.ptr<std::uint8_t>(y),
                   *c = inky_cores.ptr<std::uint8_t>(y);
        const auto *cd = colour_darkness.ptr<float>(y), *hb = hue_blue.ptr<float>(y);
        for (int x = 0; x < size.width; ++x)
            if (r[x] && (l[x] || c[x]) && cd[x] >= .3f)
                reference[bin_of(cd[x])].push_back(hb[x]);
    }
    std::array<float, kBins> print_hue{}, hue_spread{};
    std::vector<int> known;
    for (int k = 0; k < kBins; ++k)
        if (reference[k].size() >= 50) {
            const double middle = clampedRankQuantileOrNaN(reference[k], .5);
            for (auto &value : reference[k])
                value = std::abs(value - middle);
            print_hue[k] = static_cast<float>(middle);
            hue_spread[k] = static_cast<float>(
                std::max(.01, 1.4826 * clampedRankQuantileOrNaN(reference[k], .5)));
            known.push_back(k);
        }
    if (known.empty())
        return graphite;
    for (int k = 0; k < kBins; ++k) {
        const int nearest = *std::min_element(known.begin(), known.end(), [&](int a, int b) {
            return std::abs(a - k) < std::abs(b - k);
        });
        print_hue[k] = print_hue[nearest];
        hue_spread[k] = hue_spread[nearest];
    }
    const int cell = std::max(4, static_cast<int>(std::lround(16 * resolution)));
    cv::Mat line_sum = cv::Mat::zeros((size.height + cell - 1) / cell,
                                      (size.width + cell - 1) / cell, CV_32F),
            line_count = line_sum.clone();
    std::vector<double> line_darkness;
    for (int y = 0; y < size.height; ++y) {
        const auto *r = ridge.ptr<std::uint8_t>(y), *l = lines.ptr<std::uint8_t>(y);
        const auto *d = darkness.ptr<float>(y);
        auto *s = line_sum.ptr<float>(y / cell), *n = line_count.ptr<float>(y / cell);
        for (int x = 0; x < size.width; ++x)
            if (r[x] && l[x]) {
                s[x / cell] += d[x];
                n[x / cell] += 1.f;
                if ((x + y) % 5 == 0)
                    line_darkness.push_back(d[x]);
            }
    }
    cv::Mat focus(line_sum.size(), CV_32F, cv::Scalar(1));
    if (line_darkness.size() >= 50) {
        const float page_lines = static_cast<float>(clampedRankQuantileOrNaN(line_darkness, .5));
        const int reach = 2 * static_cast<int>(std::lround(100 * resolution / cell)) + 1;
        cv::blur(line_sum, line_sum, {reach, reach}, {-1, -1}, cv::BORDER_CONSTANT);
        cv::blur(line_count, line_count, {reach, reach}, {-1, -1}, cv::BORDER_CONSTANT);
        const float enough = 20.f / (reach * reach);
        for (int y = 0; y < focus.rows; ++y) {
            const auto *s = line_sum.ptr<float>(y), *n = line_count.ptr<float>(y);
            auto *f = focus.ptr<float>(y);
            for (int x = 0; x < focus.cols; ++x)
                if (n[x] > enough && page_lines > 0)
                    f[x] = s[x] / n[x] / page_lines;
        }
    }
    cv::Mat apart, tinted, beside_lines, beside_ink;
    detail::dilate(lines | inky, apart, cv::Mat::ones(3, 3, CV_8U));
    detail::dilate(vivid, tinted, disc(10 * resolution));
    detail::dilate(lines, beside_lines, disc(3 * resolution));
    detail::dilate(inky, beside_ink, disc(3 * resolution));
    cv::Mat labels, stats, centroids;
    const int count =
        detail::connectedComponentsWithStats(marks & ~unlike & ~apart, labels, stats, centroids, 8);
    std::vector<std::vector<double>> offsets(count);
    std::vector<double> spreads(count, 0.), depths(count, 0.);
    std::vector<int> areas(count, 0), deep(count, 0), wide(count, 0), near_ink(count, 0),
        edging(count, 0), lining(count, 0);
    const float wide_half = static_cast<float>(2.5 * resolution);
    for (int y = 0; y < size.height; ++y) {
        const auto *label = labels.ptr<int>(y);
        const auto *r = ridge.ptr<std::uint8_t>(y), *t = tinted.ptr<std::uint8_t>(y),
                   *o = near_outline.ptr<std::uint8_t>(y), *b = beside_lines.ptr<std::uint8_t>(y),
                   *i = beside_ink.ptr<std::uint8_t>(y);
        const auto *cd = colour_darkness.ptr<float>(y), *hb = hue_blue.ptr<float>(y),
                   *w = half_width.ptr<float>(y);
        const auto *f = focus.ptr<float>(y / cell);
        for (int x = 0; x < size.width; ++x) {
            const int piece = label[x];
            if (!piece)
                continue;
            ++areas[piece];
            edging[piece] += o[x] ? 1 : 0;
            lining[piece] += b[x] ? 1 : 0;
            near_ink[piece] += i[x] ? 1 : 0;
            if (w[x] > 0) {
                depths[piece] += w[x];
                ++deep[piece];
            }
            if (r[x] && !t[x] && cd[x] >= .4f && f[x / cell] >= .87f) {
                const int k = bin_of(cd[x]);
                offsets[piece].push_back(hb[x] - print_hue[k]);
                spreads[piece] += hue_spread[k];
                wide[piece] += w[x] >= wide_half ? 1 : 0;
            }
        }
    }
    std::vector<int> first_line(count, 0);
    std::vector<std::uint8_t> joining(count, 0);
    for (int y = 0; y < size.height; ++y) {
        const auto *n = line_numbers.ptr<int>(y);
        const auto *m = marks.ptr<std::uint8_t>(y);
        for (int x = 0; x < size.width; ++x) {
            if (!n[x] || !m[x])
                continue;
            for (int v = std::max(0, y - 2); v <= std::min(size.height - 1, y + 2); ++v) {
                const auto *label = labels.ptr<int>(v);
                for (int u = std::max(0, x - 2); u <= std::min(size.width - 1, x + 2); ++u) {
                    const int piece = label[u];
                    if (!piece)
                        continue;
                    if (!first_line[piece])
                        first_line[piece] = n[x];
                    else if (first_line[piece] != n[x])
                        joining[piece] = 1;
                }
            }
        }
    }
    const double margin = .03 + .02 * caution;
    std::vector<std::uint8_t> grey(count, 0);
    for (int piece = 1; piece < count; ++piece) {
        const auto samples = offsets[piece].size();
        if (joining[piece] || areas[piece] < 30 * resolution * resolution ||
            samples < 8 * resolution ||
            depths[piece] < 1.6 * resolution * std::max(1, deep[piece]) ||
            wide[piece] * 2 < static_cast<int>(samples) || near_ink[piece] * 3 > areas[piece] ||
            edging[piece] * 3 > areas[piece] || lining[piece] * 2 > areas[piece])
            continue;
        const double spread = spreads[piece] / samples;
        grey[piece] = clampedRankQuantileOrNaN(offsets[piece], .5) >
                              std::max(margin, 3 * spread / std::sqrt(samples / 4.))
                          ? 255
                          : 0;
    }
    parallelChunks(size.height, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *label = labels.ptr<int>(y);
            auto *g = graphite.ptr<std::uint8_t>(y);
            for (int x = 0; x < size.width; ++x)
                g[x] = grey[label[x]];
        }
    });
    return graphite;
}

class MarkCheckpoint {
  public:
    explicit MarkCheckpoint(const PipelineCallbacks &callbacks) : callbacks_(callbacks) {}
    void operator()(int row = 0) const {
        if (row % 32 == 0)
            checkCancelled(callbacks_);
    }

  private:
    const PipelineCallbacks &callbacks_;
};
struct MarkSurface {
    cv::Mat light, paper, darkness, edge, noise;
    double sigma;
};
MarkSurface measureMarkSurface(const cv::Mat &bgr, const cv::Mat &page, const PageResult &fit,
                               double resolution, const MarkCheckpoint &check) {
    const cv::Size size = bgr.size();
    cv::Mat light = linearLight(bgr);
    const double smoothing = .8 * resolution;
    check();
    cv::Mat smoothed;
    detail::gaussianBlur(light, smoothed, {0, 0}, smoothing);
    check();
    cv::Mat paper;
    const int step = static_cast<int>(resolution);
    if (step < 2)
        paper = paperAverage(light, smoothed, page, staffInteriors(fit, size), resolution);
    else {
        cv::Mat coarse_light, coarse_smoothed, coarse_page, coarse_interiors;
        const cv::Size coarse_size((size.width + step - 1) / step, (size.height + step - 1) / step);
        cv::resize(light, coarse_light, coarse_size, 0, 0, cv::INTER_AREA);
        cv::resize(smoothed, coarse_smoothed, coarse_size, 0, 0, cv::INTER_AREA);
        cv::resize(page, coarse_page, coarse_size, 0, 0, cv::INTER_NEAREST);
        cv::resize(staffInteriors(fit, size), coarse_interiors, coarse_size, 0, 0,
                   cv::INTER_NEAREST);
        cv::resize(paperAverage(coarse_light, coarse_smoothed, coarse_page, coarse_interiors,
                                resolution / step),
                   paper, size, 0, 0, cv::INTER_LINEAR);
    }
    cv::Mat paper_luminance = luminanceOf(paper);

    check();
    cv::Mat signed_darkness = luminanceOf(smoothed);
    smoothed.release();
    check();
    cv::Mat raw = luminanceOf(light), darkness(size, CV_32F);
    parallelChunks(size.height, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *p = paper_luminance.ptr<float>(y);
            auto *v = signed_darkness.ptr<float>(y), *d = darkness.ptr<float>(y),
                 *r = raw.ptr<float>(y);
            for (int x = 0; x < size.width; ++x) {
                const float paper_value = std::max(1e-4f, p[x]);
                v[x] = 1.f - v[x] / paper_value;
                d[x] = std::clamp(v[x], 0.f, 1.f);
                r[x] = std::clamp(1.f - r[x] / paper_value, 0.f, 1.f);
            }
        }
    });
    paper_luminance.release();
    check();
    cv::Mat edge = edgeStrength(raw);
    const double sigma = std::hypot(blurSigma(raw, edge, resolution), smoothing);
    raw.release();

    check();
    cv::Mat noise = textureNoise(signed_darkness, resolution);
    signed_darkness.release();
    return {std::move(light), std::move(paper), std::move(darkness),
            std::move(edge),  std::move(noise), sigma};
}
struct PaperDiscoloration {
    int block;
    cv::Mat blue, green;
};
PaperDiscoloration measurePaperDiscoloration(const cv::Mat &light, const cv::Mat &marks,
                                             const cv::Mat &page, double resolution,
                                             const MarkCheckpoint &check) {
    const cv::Size size = light.size();
    const int block = std::max(1, static_cast<int>(std::lround(4 * resolution)));
    cv::Mat clear;
    detail::dilate(marks, clear, disc(3 * resolution));
    clear = page & ~clear;
    const cv::Size coarse((size.width + block - 1) / block, (size.height + block - 1) / block);
    cv::Mat sum = cv::Mat::zeros(coarse, CV_32FC3), weight = cv::Mat::zeros(coarse, CV_32F);
    for (int y = 0; y < size.height; ++y) {
        check(y);
        const auto *c = clear.ptr<std::uint8_t>(y);
        const auto *l = light.ptr<cv::Vec3f>(y);
        auto *s = sum.ptr<cv::Vec3f>(y / block);
        auto *w = weight.ptr<float>(y / block);
        for (int x = 0; x < size.width; ++x)
            if (c[x]) {
                s[x / block] += l[x];
                w[x / block] += 1.f;
            }
    }
    std::vector<double> blues, greens;
    const float full = .9f * block * block;
    for (int y = 0; y < coarse.height; ++y) {
        check(y);
        const auto *s = sum.ptr<cv::Vec3f>(y);
        const auto *w = weight.ptr<float>(y);
        for (int x = 0; x < coarse.width; ++x)
            if (w[x] >= full && s[x][2] > 0) {
                blues.push_back(std::log(std::max(1e-6f, s[x][0]) / s[x][2]));
                greens.push_back(std::log(std::max(1e-6f, s[x][1]) / s[x][2]));
            }
    }
    const double page_blue = blues.empty() ? 0. : clampedRankQuantileOrNaN(blues, .5),
                 page_green = greens.empty() ? 0. : clampedRankQuantileOrNaN(greens, .5);
    const double radius = 12 * resolution / block;
    cv::GaussianBlur(sum, sum, {0, 0}, radius);
    cv::GaussianBlur(weight, weight, {0, 0}, radius);
    const float enough = .1f * block * block;
    cv::Mat discoloured_blue = cv::Mat::zeros(coarse, CV_32F),
            discoloured_green = cv::Mat::zeros(coarse, CV_32F);
    for (int y = 0; y < coarse.height; ++y) {
        check(y);
        const auto *s = sum.ptr<cv::Vec3f>(y);
        const auto *w = weight.ptr<float>(y);
        auto *b = discoloured_blue.ptr<float>(y), *g = discoloured_green.ptr<float>(y);
        for (int x = 0; x < coarse.width; ++x)
            if (w[x] >= enough && s[x][2] > 0) {
                b[x] = static_cast<float>(std::log(std::max(1e-6f, s[x][0]) / s[x][2]) - page_blue);
                g[x] =
                    static_cast<float>(std::log(std::max(1e-6f, s[x][1]) / s[x][2]) - page_green);
            }
    }
    return {block, std::move(discoloured_blue), std::move(discoloured_green)};
}
struct MarkColor {
    cv::Mat darkness, blue, green, gray_density, color_density;
};
MarkColor measureMarkColor(cv::Mat &light, const cv::Mat &paper, const cv::Mat &marks,
                           double resolution, const MarkCheckpoint &check) {
    const cv::Size size = light.size();
    check();
    cv::Mat colour;
    detail::gaussianBlur(light, colour, {0, 0}, 1.6 * resolution);
    light.release();
    cv::Mat colour_darkness(size, CV_32F), hue_blue(size, CV_32F), hue_green(size, CV_32F);
    cv::Mat grey_density(size, CV_32F), colour_density(size, CV_32F);
    const float weight_sum = kLuminance[0] + kLuminance[1] + kLuminance[2];
    check();
    parallelChunks(size.height, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *c = colour.ptr<cv::Vec3f>(y), *p = paper.ptr<cv::Vec3f>(y);
            const auto *m = marks.ptr<std::uint8_t>(y);
            auto *cd = colour_darkness.ptr<float>(y);
            auto *hb = hue_blue.ptr<float>(y), *hg = hue_green.ptr<float>(y);
            auto *gd = grey_density.ptr<float>(y), *od = colour_density.ptr<float>(y);
            for (int x = 0; x < size.width; ++x) {
                cv::Vec3f share;
                for (int k = 0; k < 3; ++k)
                    share[k] = std::clamp(c[x][k] / std::max(1e-4f, p[x][k]), 0.f, 1.5f);
                const float lum = (share[0] * kLuminance[0] + share[1] * kLuminance[1] +
                                   share[2] * kLuminance[2]) /
                                  weight_sum;
                cd[x] = std::clamp(1.f - lum, 0.f, 1.f);
                const float per = 1.f / std::max(cd[x], .05f);
                hb[x] = (share[0] - share[2]) * per;
                hg[x] = (share[1] - share[2]) * per;
                if (!m[x])
                    continue;
                cv::Vec3f density;
                for (int k = 0; k < 3; ++k)
                    density[k] = -std::log(std::clamp(share[k], 1e-3f, 1.f));
                gd[x] = (density[0] + density[1] + density[2]) / 3;
                od[x] = std::sqrt((density[0] - gd[x]) * (density[0] - gd[x]) +
                                  (density[1] - gd[x]) * (density[1] - gd[x]) +
                                  (density[2] - gd[x]) * (density[2] - gd[x]));
            }
        }
    });
    colour.release();
    return {std::move(colour_darkness), std::move(hue_blue), std::move(hue_green),
            std::move(grey_density), std::move(colour_density)};
}
constexpr int kShades = 10;
constexpr int kWidths = 9;
int widthBin(float half_width, double unit) {
    return std::min(kWidths - 1, static_cast<int>(std::lround(half_width / unit)));
}

enum Verdict : std::uint8_t { kPage, kHandwriting, kPrint };
struct Outline {
    int along = 0, near = 0, framed = 0, cut = 0;
};
bool alongOutline(int total, int extent, const Outline &outline, double page_size) {
    return outline.along * 5 > total * 3 || outline.cut >= .05 * page_size ||
           (extent >= .15 * page_size &&
            (outline.near * 5 > total * 3 || outline.framed * 5 > total * 3));
}
double hueOffset(double blue_offset, double green_offset, double tint_blue, double tint_green) {
    const double along = blue_offset * tint_blue + green_offset * tint_green;
    if (along > 0) {
        blue_offset -= along * tint_blue;
        green_offset -= along * tint_green;
    }
    return std::hypot(blue_offset, green_offset);
}
struct Stroke {
    int length = 0, half = 0, area = 0;
    Outline outline;
    int left = std::numeric_limits<int>::max(), top = std::numeric_limits<int>::max(), right = -1,
        bottom = -1;
    double far = 0, near = std::numeric_limits<double>::max(), blue = 0, green = 0, shade = 0,
           depth = 0;
    double tint_blue = 0, tint_green = 0, tint_shade = 0, tint_density = 0;
    double paper_blue = 0, paper_green = 0;
    float deepest = -1.f;
    cv::Point deepest_block;
    int tinted = 0;
    std::vector<float> darkness, rank, edges, scores, halves, contrasts;
};

double quantile(const std::vector<float> &values, double fraction) {
    return clampedRankQuantileOrNaN(std::vector<float>(values), fraction);
}

double strokeWidth(const Stroke &stroke) {
    return stroke.half ? std::max(1., 4 * (stroke.depth / stroke.half - .5)) : 1.;
}

json strokeBox(const Stroke &stroke) {
    return {stroke.left, stroke.top, stroke.right - stroke.left + 1,
            stroke.bottom - stroke.top + 1};
}

struct StrokeReference {
    double caution, resolution, sigma, typical_noise, page_size, width_unit;
    int lowest;
    const std::array<double, kShades> &print_blue, &print_green, &print_spread;
    double tint_blue, tint_green;
    const cv::Mat &discoloured_blue, &discoloured_green, &discoloured_along;
    const std::array<float, kWidths> &print_levels;
    double pen;
};
struct StrokeClassification {
    std::vector<std::uint8_t> verdict, sure;
    int handwritten_strokes, by_colour, by_graphite, doubtful_strokes, discoloured;
    bool coloured_print;
    json stroke_report;
    std::vector<std::uint8_t> ambiguous_print;
};
StrokeClassification classifyStrokes(const std::vector<Stroke> &strokes,
                                     const std::vector<int> &index, int neutral_count,
                                     int grey_start, const StrokeReference &reference,
                                     const MarkCheckpoint &check) {
    const auto &caution = reference.caution;
    const auto &resolution = reference.resolution;
    const auto &sigma = reference.sigma;
    const auto &typical_noise = reference.typical_noise;
    const auto &page_size = reference.page_size;
    const auto &width_unit = reference.width_unit;
    const auto &lowest = reference.lowest;
    const auto &print_blue = reference.print_blue;
    const auto &print_green = reference.print_green;
    const auto &print_spread = reference.print_spread;
    const auto &tint_blue = reference.tint_blue;
    const auto &tint_green = reference.tint_green;
    const auto &discoloured_blue = reference.discoloured_blue;
    const auto &discoloured_green = reference.discoloured_green;
    const auto &discoloured_along = reference.discoloured_along;
    const int count = static_cast<int>(index.size());
    const double faint = std::max(.10 + .08 * caution, 3.5 * typical_noise);
    const double light_rank = .01 + .09 * (1 - caution) * (1 - caution);
    const double soft_edges = .8 - .15 * caution, broad_width = 1.1 + .4 * caution;
    const double colour_limit = 4 + 6 * caution;
    const bool print_known = lowest >= 0;
    const auto colour_offset_of = [&](double blue, double green, double shade, double samples) {
        const int k = std::clamp(static_cast<int>(shade * kShades), 0, kShades - 1);
        return hueOffset(blue - print_blue[k], green - print_green[k], tint_blue, tint_green) /
               print_spread[k] * std::sqrt(std::min(samples, 100.) / 10.);
    };
    const auto discolouration_of = [&](double blue, double green, double shade, double samples) {
        const int k = std::clamp(static_cast<int>(shade * kShades), 0, kShades - 1);
        return ((blue - print_blue[k]) * tint_blue + (green - print_green[k]) * tint_green) /
               print_spread[k] * std::sqrt(std::min(samples, 100.) / 10.);
    };
    const auto of_the_paper = [&](const Stroke &stroke) {
        if (stroke.deepest <= .08 || !stroke.length)
            return false;
        const double blue = stroke.tinted ? stroke.tint_blue / stroke.tint_density
                                          : stroke.blue / std::max(1, stroke.length),
                     green = stroke.tinted ? stroke.tint_green / stroke.tint_density
                                           : stroke.green / std::max(1, stroke.length);
        const double warm = blue * tint_blue + green * tint_green,
                     across = green * tint_blue - blue * tint_green;
        const bool pale = quantile(stroke.darkness, .5) < .27;
        if ((pale ? warm > .25 : warm > .5) && std::abs(across) < .3 * warm)
            return true;
        if (!pale)
            return false;
        const double paper_blue = stroke.paper_blue / stroke.area,
                     paper_green = stroke.paper_green / stroke.area;
        if (paper_blue * tint_blue + paper_green * tint_green <= .12)
            return false;
        cv::Point deepest = stroke.deepest_block;
        const cv::Rect around =
            cv::Rect(deepest.x - 3, deepest.y - 3, 7, 7) & cv::Rect({}, discoloured_along.size());
        for (int y = around.y; y < around.y + around.height; ++y)
            for (int x = around.x; x < around.x + around.width; ++x)
                if (discoloured_along.at<float>(y, x) >= stroke.deepest)
                    deepest = {x, y};
        const double deepest_blue = discoloured_blue.at<float>(deepest),
                     deepest_green = discoloured_green.at<float>(deepest);
        const double norm = std::max(1e-6, std::hypot(deepest_blue, deepest_green));
        const double along_blue = deepest_blue / norm, along_green = deepest_green / norm;
        return blue * along_blue + green * along_green > -.1 &&
               std::abs(green * along_blue - blue * along_green) < .3;
    };
    const auto median_of = [](const std::vector<float> &values) { return quantile(values, .5); };
    const auto lighter = [&](const Stroke &stroke) {
        return reference.print_levels[widthBin(static_cast<float>(median_of(stroke.halves)),
                                               width_unit)] -
               median_of(stroke.darkness);
    };
    const auto tint_offset = [&](const Stroke &stroke) {
        return colour_offset_of(
            stroke.tint_blue / stroke.tint_density, stroke.tint_green / stroke.tint_density,
            stroke.tint_shade / stroke.tint_density, stroke.tinted / (8 * resolution * resolution));
    };
    const auto crayon = [&](const Stroke &stroke) {
        return strokeWidth(stroke) >= 2.4 * reference.pen && stroke.length >= 10 * resolution;
    };
    int print_like_colour = 0;
    for (int label = neutral_count; label < grey_start && print_known; ++label)
        if (index[label] >= 0) {
            const auto &stroke = strokes[index[label]];
            print_like_colour +=
                stroke.tinted && stroke.length >= 3 && tint_offset(stroke) > colour_limit &&
                strokeWidth(stroke) <= 1.6 * reference.pen && lighter(stroke) <= .25;
        }
    const bool coloured_print = print_like_colour >= 20;
    std::vector<std::uint8_t> verdict(count, kPage), sure(count, 0);
    std::vector<std::uint8_t> ambiguous_print(count, 0);
    int handwritten_strokes = 0, by_colour = 0, by_graphite = 0, doubtful_strokes = 0,
        discoloured = 0;
    json stroke_report = json::array();
    for (int label = 1; label < count; ++label) {
        check(label);
        if (index[label] < 0)
            continue;
        auto &stroke = strokes[index[label]];
        const int area = stroke.area;
        const int extent = std::max(stroke.right - stroke.left, stroke.bottom - stroke.top) + 1;
        const bool beside_print =
            !stroke.outline.cut && extent <= .03 * page_size && stroke.near <= .5 * extent;
        const bool outline = !beside_print && alongOutline(area, extent, stroke.outline, page_size);
        const bool stroked = (label < neutral_count || label >= grey_start) && stroke.length &&
                             median_of(stroke.contrasts) >= .08;
        if (!stroked && of_the_paper(stroke)) {
            ++discoloured;
            continue;
        }
        if (!outline && print_known && stroke.length && stroke.half && std::isfinite(stroke.blue) &&
            std::isfinite(stroke.green) && std::isfinite(stroke.shade)) {
            CropMarkEvidence evidence{print_known, strokeWidth(stroke), sigma, 0.};
            if (unresolvedPrintProfile(evidence)) {
                if (quantile(stroke.darkness, .5) >= faint) {
                    evidence.pigment_distance =
                        colour_offset_of(stroke.blue / stroke.length, stroke.green / stroke.length,
                                         stroke.shade / stroke.length, 10.);
                    ambiguous_print[label] = unresolvedOriginalInk(evidence);
                }
            }
        }
        if (label >= grey_start) {
            if (outline || !stroke.length || median_of(stroke.scores) > -1.5)
                continue;
            verdict[label] = kHandwriting;
            sure[label] = 192;
            ++handwritten_strokes;
            ++by_graphite;
            if (stroke_report.size() < 300)
                stroke_report.push_back({{"box", strokeBox(stroke)}, {"graphite", true}});
            continue;
        }
        if (label >= neutral_count) {
            const double colour_offset =
                !stroke.tinted ? 0.
                               : colour_offset_of(stroke.tint_blue / stroke.tint_density,
                                                  stroke.tint_green / stroke.tint_density,
                                                  stroke.tint_shade / stroke.tint_density,
                                                  stroke.tinted / (8 * resolution * resolution));
            if (outline)
                continue;
            const double yellowing =
                !stroke.tinted ? 0.
                               : discolouration_of(stroke.tint_blue / stroke.tint_density,
                                                   stroke.tint_green / stroke.tint_density,
                                                   stroke.tint_shade / stroke.tint_density,
                                                   stroke.tinted / (8 * resolution * resolution));
            if (colour_offset <= colour_limit || yellowing > colour_offset ||
                (coloured_print && !crayon(stroke))) {
                verdict[label] = kPrint;
                sure[label] = 128;
                ++doubtful_strokes;
                continue;
            }
            verdict[label] = kHandwriting;
            sure[label] = colour_offset > 3 * colour_limit ? 255 : 192;
            ++handwritten_strokes;
            ++by_colour;
            if (stroke_report.size() < 300)
                stroke_report.push_back(
                    {{"box", strokeBox(stroke)}, {"colour_offset", colour_offset}});
            continue;
        }
        if (!stroke.length)
            continue;
        const double darkness_median = quantile(stroke.darkness, .5);
        const double width = strokeWidth(stroke);
        const double length = std::max(double(stroke.length), stroke.half / width);
        const bool long_enough = length >= 2.5 * width;
        const bool own = stroke.far >= 4.5 * resolution && length >= 10 * resolution &&
                         darkness_median >= faint &&
                         (long_enough || darkness_median >= 2 * faint) &&
                         (length >= 20 * resolution || darkness_median >= 2 * faint);
        if (!own || outline)
            continue;
        const bool light = !print_known || quantile(stroke.rank, .5) < light_rank;
        const double sharpness =
            quantile(stroke.edges, .9) / std::max(darkness_median, .05) * sigma;
        const double breadth = width / (2.355 * sigma);
        const bool resolved = breadth >= .9 + .2 * caution;
        const bool soft = resolved && sharpness<soft_edges, broad = breadth> broad_width &&
                          sharpness < 1 - .2 * caution;
        const bool pencil = caution >= .75 || !print_known ? soft && broad : soft || broad;
        const double colour_offset =
            colour_offset_of(stroke.blue / stroke.length, stroke.green / stroke.length,
                             stroke.shade / stroke.length, stroke.length / width_unit);
        const double discolouration =
            discolouration_of(stroke.blue / stroke.length, stroke.green / stroke.length,
                              stroke.shade / stroke.length, stroke.length / width_unit);
        const bool drawn = !soft && !broad && darkness_median >= 2 * faint && length >= 100 * width;
        if (print_known && !drawn && (!stroked || discolouration > 10 * colour_limit) &&
            discolouration > colour_limit && discolouration > 2 * colour_offset)
            continue;
        const bool other_colour =
            print_known && colour_offset > colour_limit && (!coloured_print || crayon(stroke));
        const double score = median_of(stroke.scores);
        const double spread = (quantile(stroke.halves, .75) - quantile(stroke.halves, .25)) /
                              std::max(.5, median_of(stroke.halves));
        const bool unlike_print =
            print_known && !ambiguous_print[label] &&
            (score <= -3.8 || (spread > .68 && stroke.length > 33.5 && score <= -1.5) ||
             (lighter(stroke) > .47 && score <= -2.06));
        const bool handwritten =
            unlike_print ||
            (((light && (pencil || (resolved && caution < .25 && print_known))) && score <= -2.5) ||
             (light && other_colour) || (other_colour && colour_offset > 3 * colour_limit));
        if (!handwritten) {
            verdict[label] = kPrint;
            sure[label] = 128;
            ++doubtful_strokes;
        } else {
            verdict[label] = kHandwriting;
            sure[label] = score <= -3.8 ? 255 : unlike_print ? 224 : 160;
            ++handwritten_strokes;
            by_colour += other_colour && !(light && pencil) ? 1 : 0;
            if (stroke_report.size() < 300)
                stroke_report.push_back({{"box", strokeBox(stroke)},
                                         {"darkness", darkness_median},
                                         {"width", width},
                                         {"rank", quantile(stroke.rank, .5)},
                                         {"sharpness", sharpness},
                                         {"breadth", breadth},
                                         {"colour_offset", colour_offset}});
        }
    }
    return {std::move(verdict),
            std::move(sure),
            handwritten_strokes,
            by_colour,
            by_graphite,
            doubtful_strokes,
            discoloured,
            coloured_print,
            std::move(stroke_report),
            std::move(ambiguous_print)};
}

cv::Mat assembleMarkMasks(cv::Mat &labels, const std::vector<std::uint8_t> &verdict,
                          const std::vector<std::uint8_t> &sure, cv::Mat &printed,
                          cv::Mat &confidence, double resolution, const MarkCheckpoint &check) {
    const auto size = labels.size();
    check();
    cv::Mat handwriting(size, CV_8U);
    confidence = printed.clone();
    parallelChunks(size.height, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *label = labels.ptr<int>(y);
            auto *h = handwriting.ptr<std::uint8_t>(y), *p = printed.ptr<std::uint8_t>(y),
                 *c = confidence.ptr<std::uint8_t>(y);
            for (int x = 0; x < size.width; ++x) {
                const auto v = verdict[label[x]];
                h[x] = v == kHandwriting ? 255 : 0;
                if (v == kPrint)
                    p[x] = 255;
                if (v != kPage)
                    c[x] = sure[label[x]];
            }
        }
    });
    labels.release();
    check();
    cv::Mat across;
    detail::morphologyEx(handwriting, across, cv::MORPH_CLOSE, disc(4 * resolution));
    handwriting |= across & printed;
    across.release();
    return handwriting;
}

struct PageMarks {
    cv::Mat marks, strong;
    double typical_noise;
};
PageMarks findMarks(const cv::Mat &darkness, const cv::Mat &noise, const cv::Mat &page,
                    const MarkCheckpoint &check) {
    const cv::Size size = darkness.size();
    cv::Mat weak(size, CV_8U), strong(size, CV_8U);
    constexpr int kChunk = 64;
    const int chunks = (size.height + kChunk - 1) / kChunk;
    std::vector<std::vector<float>> chunk_noise(chunks);
    parallelTasks(chunks, [&](int idx) {
        const int begin = idx * kChunk, end = std::min(size.height, begin + kChunk);
        auto &local = chunk_noise[idx];
        for (int y = begin; y < end; ++y) {
            const auto *d = darkness.ptr<float>(y), *n = noise.ptr<float>(y);
            const auto *inside = page.ptr<std::uint8_t>(y);
            auto *w = weak.ptr<std::uint8_t>(y), *s = strong.ptr<std::uint8_t>(y);
            for (int x = 0; x < size.width; ++x) {
                w[x] = inside[x] && d[x] > std::max(.05f, 3 * n[x]) ? 255 : 0;
                s[x] = inside[x] && d[x] > std::max(.10f, 5 * n[x]) ? 255 : 0;
                if (inside[x] && (x + y) % 7 == 0)
                    local.push_back(n[x]);
            }
        }
    });
    std::size_t total_noise = 0;
    for (const auto &v : chunk_noise)
        total_noise += v.size();
    std::vector<float> page_noise;
    page_noise.reserve(total_noise);
    for (const auto &v : chunk_noise)
        page_noise.insert(page_noise.end(), v.begin(), v.end());
    check();
    cv::Mat marks = reconstruct(weak, strong);
    weak.release();
    const double typical_noise =
        page_noise.empty() ? .02 : clampedRankQuantileOrNaN(std::move(page_noise), .5);
    return {std::move(marks), std::move(strong), typical_noise};
}

double inkDarkness(const cv::Mat &darkness, const cv::Mat &marks) {
    std::vector<std::size_t> offsets(marks.rows + 1);
    for (int y = 0; y < marks.rows; ++y)
        offsets[y + 1] = offsets[y] + cv::countNonZero(marks.row(y));
    if (!offsets.back())
        return 1.;
    std::vector<float> values(offsets.back());
    parallelChunks(marks.rows, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            if (offsets[y] == offsets[y + 1])
                continue;
            const auto *d = darkness.ptr<float>(y);
            const auto *m = marks.ptr<std::uint8_t>(y);
            auto at = offsets[y];
            for (int x = 0; x < marks.cols; ++x)
                if (m[x])
                    values[at++] = d[x];
        }
    });
    return std::max(.5, clampedRankQuantileOrNaN(std::move(values), .995));
}

enum : std::uint8_t { kAlong = 1, kNear = 2, kFramed = 4 };
cv::Mat outlineCodes(const cv::Mat &page, double band, double wide_band,
                     const MarkCheckpoint &check) {
    const cv::Size size = page.size();
    cv::Mat outline_code(size, CV_8U);
    cv::Mat depth, frame_depth;
    parallelTasks(2, [&](int which) {
        cv::Mat bordered;
        cv::copyMakeBorder(page, bordered, 1, 1, 1, 1,
                           which ? cv::BORDER_CONSTANT : cv::BORDER_REPLICATE, 0);
        cv::distanceTransform(bordered, which ? frame_depth : depth, cv::DIST_L2, 5);
    });
    check();
    parallelChunks(size.height, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *d = depth.ptr<float>(y + 1) + 1, *f = frame_depth.ptr<float>(y + 1) + 1;
            auto *code = outline_code.ptr<std::uint8_t>(y);
            for (int x = 0; x < size.width; ++x)
                code[x] = (d[x] < band ? kAlong : 0) | (d[x] < wide_band ? kNear : 0) |
                          (f[x] < wide_band ? kFramed : 0);
        }
    });
    return outline_code;
}
void countOutline(Outline &outline, const cv::Mat &outline_code, int x, int y) {
    const std::uint8_t code = outline_code.at<std::uint8_t>(y, x);
    outline.along += code & kAlong ? 1 : 0;
    outline.near += code & kNear ? 1 : 0;
    outline.framed += code & kFramed ? 1 : 0;
}

cv::Mat edgeBranchMarks(cv::Mat &marks, const cv::Mat &strong, const cv::Mat &outline_code,
                        double page_size, double resolution, const MarkCheckpoint &check) {
    const cv::Size size = marks.size();
    cv::Mat edge_branch_marks;
    cv::Mat labels, stats, centroids;
    const int count = detail::connectedComponentsWithStats(marks, labels, stats, centroids, 8);
    std::vector<Outline> outlines(count);
    for (int y = 0; y < size.height; ++y) {
        check(y);
        const auto *label = labels.ptr<int>(y);
        for (int x = 0; x < size.width; ++x)
            if (label[x])
                countOutline(outlines[label[x]], outline_code, x, y);
    }
    std::vector<std::uint8_t> edge(count, 0);
    for (int label = 1; label < count; ++label)
        edge[label] = alongOutline(stats.at<int>(label, cv::CC_STAT_AREA),
                                   std::max(stats.at<int>(label, cv::CC_STAT_WIDTH),
                                            stats.at<int>(label, cv::CC_STAT_HEIGHT)),
                                   outlines[label], page_size);
    cv::Mat interior = cv::Mat::zeros(size, CV_8U), seeds = interior.clone();
    check();
    parallelChunks(size.height, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *label = labels.ptr<int>(y);
            const auto *code = outline_code.ptr<std::uint8_t>(y), *s = strong.ptr<std::uint8_t>(y);
            auto *m = marks.ptr<std::uint8_t>(y), *i = interior.ptr<std::uint8_t>(y),
                 *seed = seeds.ptr<std::uint8_t>(y);
            for (int x = 0; x < size.width; ++x)
                if (edge[label[x]]) {
                    seed[x] = s[x];
                    i[x] = code[x] & kAlong ? 0 : m[x];
                    m[x] = 0;
                }
        }
    });
    if (cv::countNonZero(interior)) {
        const int seed_count =
            detail::connectedComponentsWithStats(seeds, labels, stats, centroids, 8);
        std::vector<Outline> seed_outlines(seed_count);
        for (int y = 0; y < size.height; ++y) {
            check(y);
            const auto *label = labels.ptr<int>(y);
            for (int x = 0; x < size.width; ++x)
                if (label[x])
                    countOutline(seed_outlines[label[x]], outline_code, x, y);
        }
        std::vector<std::uint8_t> rejected(seed_count, 0);
        for (int label = 1; label < seed_count; ++label) {
            const cv::Rect box = componentBox(stats, label);
            rejected[label] =
                seed_outlines[label].along > 0 || box.x == 0 || box.y == 0 ||
                box.br().x == size.width || box.br().y == size.height ||
                stats.at<int>(label, cv::CC_STAT_AREA) < 25 * resolution * resolution ||
                std::max(box.width, box.height) >= .15 * page_size;
        }
        check();
        parallelChunks(size.height, 64, [&](int begin, int end) {
            for (int y = begin; y < end; ++y) {
                const auto *label = labels.ptr<int>(y);
                const auto *i = interior.ptr<std::uint8_t>(y);
                auto *seed = seeds.ptr<std::uint8_t>(y);
                for (int x = 0; x < size.width; ++x)
                    if (rejected[label[x]] || !i[x])
                        seed[x] = 0;
            }
        });
        cv::Mat near;
        detail::dilate(seeds, near, disc(2.5 * resolution));
        edge_branch_marks = interior & near;
    }
    return edge_branch_marks;
}

struct StrokeShape {
    cv::Mat half, half_width, ridge;
};
StrokeShape strokeShape(const cv::Mat &marks, const cv::Mat &darkness, double resolution,
                        const MarkCheckpoint &check) {
    const cv::Size size = marks.size();
    check();
    cv::Mat nearby_darkest, half(size, CV_8U);
    detail::dilate(darkness, nearby_darkest, disc(2 * resolution));
    parallelChunks(size.height, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *d = darkness.ptr<float>(y), *n = nearby_darkest.ptr<float>(y);
            const auto *m = marks.ptr<std::uint8_t>(y);
            auto *h = half.ptr<std::uint8_t>(y);
            for (int x = 0; x < size.width; ++x)
                h[x] = m[x] && d[x] >= .5f * n[x] ? 255 : 0;
        }
    });
    nearby_darkest.release();
    check();
    cv::Mat half_width, widest;
    cv::distanceTransform(half, half_width, cv::DIST_L2, 5);
    detail::dilate(half_width, widest, cv::Mat::ones(3, 3, CV_8U));
    cv::Mat ridge(size, CV_8U);
    parallelChunks(size.height, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *w = half_width.ptr<float>(y), *m = widest.ptr<float>(y);
            auto *r = ridge.ptr<std::uint8_t>(y);
            for (int x = 0; x < size.width; ++x)
                r[x] = w[x] > 0 && w[x] >= m[x] - 1e-6f ? 255 : 0;
        }
    });
    return {std::move(half), std::move(half_width), std::move(ridge)};
}

struct ForeignColour {
    cv::Mat unlike, vivid;
    json ink_hue;
};
ForeignColour foreignColour(cv::Mat &cores, const cv::Mat &marks, const MarkColor &color,
                            double tint_blue, double tint_green, double caution, double resolution,
                            const MarkCheckpoint &check) {
    const cv::Size size = marks.size();
    const auto &[colour_darkness, hue_blue, hue_green, grey_density, colour_density] = color;
    std::vector<double> core_blue, core_green;
    for (int y = 0; y < size.height; ++y) {
        check(y);
        const auto *c = cores.ptr<std::uint8_t>(y);
        const auto *cd = colour_darkness.ptr<float>(y);
        const auto *hb = hue_blue.ptr<float>(y), *hg = hue_green.ptr<float>(y);
        for (int x = 0; x < size.width; ++x)
            if (c[x] && cd[x] >= .5f) {
                core_blue.push_back(hb[x]);
                core_green.push_back(hg[x]);
            }
    }
    check();
    ForeignColour foreign{cv::Mat::zeros(size, CV_8U), cv::Mat::zeros(size, CV_8U), nullptr};
    auto &unlike = foreign.unlike, &vivid = foreign.vivid;
    if (core_blue.size() <= 200)
        return foreign;
    const double blue = clampedRankQuantileOrNaN(std::move(core_blue), .5),
                 green = clampedRankQuantileOrNaN(std::move(core_green), .5);
    std::vector<double> offsets;
    cv::Mat foreign_cores = cv::Mat::zeros(size, CV_8U);
    for (int y = 0; y < size.height; ++y) {
        check(y);
        const auto *c = cores.ptr<std::uint8_t>(y);
        const auto *cd = colour_darkness.ptr<float>(y);
        const auto *hb = hue_blue.ptr<float>(y), *hg = hue_green.ptr<float>(y);
        for (int x = 0; x < size.width; ++x)
            if (c[x] && cd[x] >= .5f)
                offsets.push_back(std::hypot(hb[x] - blue, hg[x] - green));
    }
    const double spread = std::max(.02, 1.4826 * clampedRankQuantileOrNaN(offsets, .5));
    const double limit = (4 + 4 * caution) * spread;
    const double pixel_limit = (8 + 4 * caution) * spread;
    parallelChunks(size.height, 64,
                   [&, &colour_darkness = colour_darkness, &hue_blue = hue_blue,
                    &hue_green = hue_green](int begin, int end) {
                       for (int y = begin; y < end; ++y) {
                           const auto *c = cores.ptr<std::uint8_t>(y),
                                      *m = marks.ptr<std::uint8_t>(y);
                           const auto *cd = colour_darkness.ptr<float>(y);
                           const auto *hb = hue_blue.ptr<float>(y), *hg = hue_green.ptr<float>(y);
                           auto *f = foreign_cores.ptr<std::uint8_t>(y),
                                *u = unlike.ptr<std::uint8_t>(y), *v = vivid.ptr<std::uint8_t>(y);
                           for (int x = 0; x < size.width; ++x) {
                               if (!m[x])
                                   continue;
                               const double offset =
                                   hueOffset(hb[x] - blue, hg[x] - green, tint_blue, tint_green);
                               f[x] = c[x] && offset > limit ? 255 : 0;
                               u[x] = m[x] && cd[x] >= .1f && offset > pixel_limit ? 255 : 0;
                               v[x] = u[x] && cd[x] >= .2f && offset > 2 * pixel_limit ? 255 : 0;
                           }
                       }
                   });
    std::vector<double> print_density;
    for (int y = 0; y < size.height; ++y) {
        check(y);
        const auto *c = cores.ptr<std::uint8_t>(y), *u = unlike.ptr<std::uint8_t>(y);
        const auto *cd = colour_darkness.ptr<float>(y), *gd = grey_density.ptr<float>(y);
        for (int x = 0; x < size.width; ++x)
            if (c[x] && !u[x] && cd[x] >= .5f)
                print_density.push_back(gd[x]);
    }
    keepPrintUnderInk(unlike, marks, grey_density, colour_density,
                      (.5 - .25 * caution) * (print_density.empty()
                                                  ? 1.
                                                  : clampedRankQuantileOrNaN(print_density, .5)),
                      resolution);
    cores &= ~unlike;
    cv::Mat labels, stats, centroids;
    const int count = detail::connectedComponentsWithStats(cores, labels, stats, centroids, 8);
    std::vector<int> total(count, 0), odd(count, 0);
    for (int y = 0; y < size.height; ++y) {
        check(y);
        const auto *label = labels.ptr<int>(y);
        const auto *f = foreign_cores.ptr<std::uint8_t>(y);
        for (int x = 0; x < size.width; ++x)
            if (label[x]) {
                ++total[label[x]];
                odd[label[x]] += f[x] ? 1 : 0;
            }
    }
    parallelChunks(size.height, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *label = labels.ptr<int>(y);
            auto *c = cores.ptr<std::uint8_t>(y);
            for (int x = 0; x < size.width; ++x)
                if (label[x] && odd[label[x]] * 2 > total[label[x]])
                    c[x] = 0;
        }
    });
    foreign.ink_hue = {{"blue", blue}, {"green", green}, {"spread", spread}};
    return foreign;
}

struct PrintRanks {
    double width_unit = 1.;
    std::array<std::vector<float>, kWidths> profile;
    std::array<int, kWidths> profile_for{};
    int lowest = -1;
    int cell = 4;
    cv::Mat lighter;

    int widthBin(float half_width) const {
        return std::min(kWidths - 1, static_cast<int>(std::lround(half_width / width_unit)));
    }
    int printOf(float half_width) const { return profile_for[widthBin(half_width)]; }
    float rank(float half_width, float darkness, int x, int y) const {
        const int k = printOf(half_width);
        if (k < 0)
            return 1.f;
        const auto &values = profile[k];
        return float(std::lower_bound(values.begin(), values.end(),
                                      darkness * lighter.at<float>(y / cell, x / cell)) -
                     values.begin()) /
               values.size();
    }
};
PrintRanks printRanks(const StrokeShape &shape, const cv::Mat &certain, const cv::Mat &darkness,
                      double resolution, const MarkCheckpoint &check) {
    const cv::Size size = certain.size();
    const auto &[half, half_width, ridge] = shape;
    PrintRanks ranks;
    ranks.width_unit = std::max(1., resolution);
    auto &profile = ranks.profile;
    for (int y = 0; y < size.height; ++y) {
        check(y);
        const auto *r = ridge.ptr<std::uint8_t>(y), *c = certain.ptr<std::uint8_t>(y);
        const auto *w = half_width.ptr<float>(y), *d = darkness.ptr<float>(y);
        for (int x = 0; x < size.width; ++x)
            if (r[x] && c[x])
                profile[ranks.widthBin(w[x])].push_back(d[x]);
    }
    for (int k = 0; k < kWidths; ++k) {
        if (profile[k].size() >= 30) {
            std::sort(profile[k].begin(), profile[k].end());
            if (ranks.lowest < 0)
                ranks.lowest = k;
        } else
            profile[k].clear();
    }
    for (int k = 0, last = -1; k < kWidths; ++k) {
        if (!profile[k].empty())
            last = k;
        ranks.profile_for[k] = last;
    }
    const int cell = ranks.cell = std::max(4, static_cast<int>(std::lround(8 * resolution)));
    cv::Mat lighter((size.height + cell - 1) / cell, (size.width + cell - 1) / cell, CV_32F,
                    cv::Scalar(0));
    {
        cv::Mat weight = lighter.clone();
        for (int y = 0; y < size.height; ++y) {
            check(y);
            const auto *r = ridge.ptr<std::uint8_t>(y), *c = certain.ptr<std::uint8_t>(y);
            const auto *w = half_width.ptr<float>(y), *d = darkness.ptr<float>(y);
            auto *l = lighter.ptr<float>(y / cell), *n = weight.ptr<float>(y / cell);
            for (int x = 0; x < size.width; ++x)
                if (r[x] && c[x]) {
                    const int k = ranks.printOf(w[x]);
                    if (k < 0)
                        continue;
                    l[x / cell] += d[x] / std::max(.05f, profile[k][profile[k].size() / 2]);
                    ++n[x / cell];
                }
        }
        const double radius = 100 * resolution / cell;
        cv::GaussianBlur(lighter, lighter, {0, 0}, radius);
        cv::GaussianBlur(weight, weight, {0, 0}, radius);
        const float enough = static_cast<float>(20 / (2 * CV_PI * radius * radius));
        for (int y = 0; y < lighter.rows; ++y) {
            check(y);
            auto *l = lighter.ptr<float>(y);
            const auto *n = weight.ptr<float>(y);
            for (int x = 0; x < lighter.cols; ++x)
                l[x] = n[x] > enough ? std::clamp(n[x] / std::max(1e-6f, l[x]), 1.f, 1.5f) : 1.f;
        }
    }
    ranks.lighter = std::move(lighter);
    return ranks;
}

cv::Mat ridgeCrispness(const StrokeShape &shape, const cv::Mat &edge, const cv::Mat &darkness,
                       double unit, const MarkCheckpoint &check) {
    const cv::Size size = edge.size();
    std::array<std::vector<cv::Point>, kWidths> ridges;
    for (int y = 0; y < size.height; ++y) {
        const auto *r = shape.ridge.ptr<std::uint8_t>(y);
        const auto *w = shape.half_width.ptr<float>(y);
        for (int x = 0; x < size.width; ++x)
            if (r[x])
                ridges[widthBin(w[x], unit)].emplace_back(x, y);
    }
    cv::Mat crisp = cv::Mat::zeros(size, CV_32F), reach = edge;
    int prev_radius = 0;
    for (int k = 0; k < kWidths; ++k) {
        if (ridges[k].empty())
            continue;
        check();
        const int radius = static_cast<int>(std::ceil((k + .5) * unit + 1));
        if (radius > prev_radius) {
            const int step_side = 2 * (radius - prev_radius) + 1;
            cv::Mat next;
            detail::dilate(reach, next, cv::Mat::ones(step_side, step_side, CV_8U));
            reach = std::move(next);
            prev_radius = radius;
        }
        for (const auto &at : ridges[k])
            crisp.at<float>(at) = reach.at<float>(at) / std::max(darkness.at<float>(at), .05f);
    }
    return crisp;
}

struct PrintReference {
    std::array<float, kWidths> peak{}, crisp{};
    double unit = 1;
    bool known = false;
    float score(float half_width, float darkness, float crispness) const {
        const int k = widthBin(half_width, unit);
        return (darkness - peak[k]) / .1f + (crispness / crisp[k] - 1) / .3f;
    }
};

PrintReference printReference(const StrokeShape &shape, const cv::Mat &reference,
                              const cv::Mat &darkness, const cv::Mat &crisp, double unit,
                              const MarkCheckpoint &check) {
    PrintReference print;
    print.unit = unit;
    std::array<std::vector<double>, kWidths> peaks, crisps;
    for (int y = 0; y < darkness.rows; ++y) {
        check(y);
        const auto *r = shape.ridge.ptr<std::uint8_t>(y), *m = reference.ptr<std::uint8_t>(y);
        const auto *w = shape.half_width.ptr<float>(y), *d = darkness.ptr<float>(y),
                   *c = crisp.ptr<float>(y);
        for (int x = 0; x < darkness.cols; ++x)
            if (r[x] && m[x]) {
                const int k = widthBin(w[x], unit);
                peaks[k].push_back(d[x]);
                crisps[k].push_back(c[x]);
            }
    }
    std::vector<int> known;
    for (int k = 0; k < kWidths; ++k)
        if (peaks[k].size() >= 50) {
            print.peak[k] = static_cast<float>(clampedRankQuantileOrNaN(peaks[k], .5));
            print.crisp[k] = static_cast<float>(clampedRankQuantileOrNaN(crisps[k], .5));
            known.push_back(k);
        }
    if (known.empty())
        return print;
    for (int k = 0; k < kWidths; ++k) {
        const auto above = std::lower_bound(known.begin(), known.end(), k);
        if (above != known.end() && *above == k)
            continue;
        const int from = above == known.begin() ? *above : *(above - 1);
        const int to = above == known.end() ? known.back() : *above;
        const float t = to == from ? 0.f : float(k - from) / (to - from);
        print.peak[k] = print.peak[from] + (print.peak[to] - print.peak[from]) * t;
        print.crisp[k] = print.crisp[from] + (print.crisp[to] - print.crisp[from]) * t;
    }
    for (auto &value : print.crisp)
        value = std::max(value, .02f);
    print.known = true;
    return print;
}

cv::Mat printScore(const StrokeShape &shape, const cv::Mat &darkness, const cv::Mat &crisp,
                   const PrintReference &print) {
    cv::Mat score(darkness.size(), CV_32F, cv::Scalar(-100));
    if (!print.known)
        return score;
    parallelChunks(darkness.rows, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *r = shape.ridge.ptr<std::uint8_t>(y);
            const auto *w = shape.half_width.ptr<float>(y), *d = darkness.ptr<float>(y),
                       *c = crisp.ptr<float>(y);
            auto *s = score.ptr<float>(y);
            for (int x = 0; x < darkness.cols; ++x)
                if (r[x])
                    s[x] = print.score(w[x], d[x], c[x]);
        }
    });
    return score;
}

struct PrintHues {
    std::array<double, kShades> blue{}, green{}, spread{};
};
PrintHues printHues(const cv::Mat &ridge, const cv::Mat &printed, const MarkColor &color,
                    const MarkCheckpoint &check) {
    const cv::Size size = printed.size();
    const auto &[colour_darkness, hue_blue, hue_green, grey_density, colour_density] = color;
    PrintHues hues;
    auto &[print_blue, print_green, print_spread] = hues;
    std::array<std::vector<double>, kShades> blue, green;
    for (int y = 0; y < size.height; ++y) {
        check(y);
        const auto *r = ridge.ptr<std::uint8_t>(y), *p = printed.ptr<std::uint8_t>(y);
        const auto *cd = colour_darkness.ptr<float>(y);
        const auto *hb = hue_blue.ptr<float>(y), *hg = hue_green.ptr<float>(y);
        for (int x = 0; x < size.width; ++x)
            if (r[x] && p[x]) {
                const int k = std::min(kShades - 1, static_cast<int>(cd[x] * kShades));
                blue[k].push_back(hb[x]);
                green[k].push_back(hg[x]);
            }
    }
    std::vector<int> known;
    for (int k = 0; k < kShades; ++k)
        if (blue[k].size() >= 40) {
            print_blue[k] = clampedRankQuantileOrNaN(blue[k], .5);
            print_green[k] = clampedRankQuantileOrNaN(green[k], .5);
            std::vector<double> offsets;
            for (std::size_t i = 0; i < blue[k].size(); ++i)
                offsets.push_back(
                    std::hypot(blue[k][i] - print_blue[k], green[k][i] - print_green[k]));
            print_spread[k] = 1.4826 * clampedRankQuantileOrNaN(offsets, .5);
            known.push_back(k);
        }
    for (int k = 0; k < kShades; ++k) {
        if (std::find(known.begin(), known.end(), k) != known.end())
            continue;
        if (known.empty()) {
            print_spread[k] = .05;
            continue;
        }
        const auto above = std::lower_bound(known.begin(), known.end(), k);
        const int from = above == known.begin() ? *above : *(above - 1);
        const int to = above == known.end() ? known.back() : *above;
        const double t = to == from ? 0. : double(k - from) / (to - from);
        print_blue[k] = print_blue[from] + (print_blue[to] - print_blue[from]) * t;
        print_green[k] = print_green[from] + (print_green[to] - print_green[from]) * t;
        print_spread[k] = print_spread[from] + (print_spread[to] - print_spread[from]) * t;
    }
    for (auto &spread : print_spread)
        spread = std::max(spread, .02);
    return hues;
}

struct StrokeLabels {
    cv::Mat labels;
    int neutral_count, grey_start, count;
};
StrokeLabels strokeLabels(cv::Mat &marks, cv::Mat &unlike, cv::Mat &graphite,
                          const cv::Mat &printed, double resolution, const MarkCheckpoint &check) {
    const cv::Size size = marks.size();
    check();
    cv::Mat candidates = marks & ~printed;
    marks.release();
    cv::Mat coloured;
    detail::dilate(unlike, coloured, disc(2 * resolution));
    unlike.release();
    coloured &= candidates;
    cv::Mat grey = graphite & candidates & ~coloured;
    graphite.release();
    cv::Mat labels, coloured_labels, grey_labels, joined;
    const int neutral_count =
        cv::connectedComponents(candidates & ~coloured & ~grey, labels, 8, CV_32S);
    candidates.release();
    detail::morphologyEx(coloured, joined, cv::MORPH_CLOSE, disc(3 * resolution));
    const int grey_start =
        neutral_count - 1 +
        cv::connectedComponents(coloured | (joined & printed), coloured_labels, 8, CV_32S);
    const int count = grey_start - 1 + cv::connectedComponents(grey, grey_labels, 8, CV_32S);
    parallelChunks(size.height, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            auto *label = labels.ptr<int>(y);
            const auto *c = coloured.ptr<std::uint8_t>(y), *g = grey.ptr<std::uint8_t>(y);
            const auto *joined_label = coloured_labels.ptr<int>(y),
                       *grey_label = grey_labels.ptr<int>(y);
            for (int x = 0; x < size.width; ++x)
                if (c[x])
                    label[x] = neutral_count - 1 + joined_label[x];
                else if (g[x])
                    label[x] = grey_start - 1 + grey_label[x];
        }
    });
    return {std::move(labels), neutral_count, grey_start, count};
}

struct StrokeMeasurements {
    std::vector<int> index;
    std::vector<Stroke> strokes;
};
StrokeMeasurements
measureStrokes(const StrokeLabels &stroke_labels, const StrokeShape &shape, const cv::Mat &darkness,
               const cv::Mat &to_print, const cv::Mat &edge, const MarkColor &color,
               const PaperDiscoloration &discoloration, const cv::Mat &deepest_along,
               const cv::Mat &outline_code, const PrintRanks &ranks, const cv::Mat &score,
               const cv::Mat &contrast, double resolution, const MarkCheckpoint &check) {
    const auto &labels = stroke_labels.labels;
    const int count = stroke_labels.count;
    const cv::Size size = labels.size();
    const auto &[half, half_width, ridge] = shape;
    const auto &[colour_darkness, hue_blue, hue_green, grey_density, colour_density] = color;
    const auto &[block, discoloured_blue, discoloured_green] = discoloration;
    const double smallest = 30 * resolution * resolution;
    std::vector<int> index(count, -1);
    int measured = 0;
    {
        std::vector<int> areas(count, 0);
        for (int y = 0; y < size.height; ++y) {
            check(y);
            const auto *label = labels.ptr<int>(y);
            for (int x = 0; x < size.width; ++x)
                ++areas[label[x]];
        }
        for (int label = 1; label < count; ++label)
            if (areas[label] >= smallest)
                index[label] = measured++;
    }
    check();
    std::vector<Stroke> strokes(measured);
    for (int y = 0; y < size.height; ++y) {
        check(y);
        const auto *label = labels.ptr<int>(y);
        const auto *r = ridge.ptr<std::uint8_t>(y), *h = half.ptr<std::uint8_t>(y);
        const auto *d = darkness.ptr<float>(y), *w = half_width.ptr<float>(y),
                   *t = to_print.ptr<float>(y), *e = edge.ptr<float>(y),
                   *cd = colour_darkness.ptr<float>(y), *hb = hue_blue.ptr<float>(y),
                   *hg = hue_green.ptr<float>(y), *gd = grey_density.ptr<float>(y);
        const auto *db = discoloured_blue.ptr<float>(y / block),
                   *dg = discoloured_green.ptr<float>(y / block),
                   *da = deepest_along.ptr<float>(y / block);
        for (int x = 0; x < size.width; ++x) {
            if (index[label[x]] < 0)
                continue;
            auto &stroke = strokes[index[label[x]]];
            ++stroke.area;
            stroke.paper_blue += db[x / block];
            stroke.paper_green += dg[x / block];
            if (da[x / block] > stroke.deepest) {
                stroke.deepest = da[x / block];
                stroke.deepest_block = {x / block, y / block};
            }
            stroke.left = std::min(stroke.left, x);
            stroke.right = std::max(stroke.right, x);
            stroke.top = std::min(stroke.top, y);
            stroke.bottom = std::max(stroke.bottom, y);
            stroke.far = std::max(stroke.far, double(t[x]));
            stroke.near = std::min(stroke.near, double(t[x]));
            if (h[x]) {
                ++stroke.half;
                stroke.depth += w[x];
            }
            stroke.edges.push_back(e[x]);
            countOutline(stroke.outline, outline_code, x, y);
            if (r[x]) {
                ++stroke.length;
                stroke.scores.push_back(score.at<float>(y, x));
                stroke.halves.push_back(w[x]);
                stroke.contrasts.push_back(contrast.at<float>(y, x));
                stroke.darkness.push_back(d[x]);
                stroke.rank.push_back(ranks.rank(w[x], d[x], x, y));
                stroke.blue += hb[x];
                stroke.green += hg[x];
                stroke.shade += cd[x];
            }
            if (cd[x] >= .1f) {
                const double density = std::max(gd[x], .05f);
                ++stroke.tinted;
                stroke.tint_blue += hb[x] * density;
                stroke.tint_green += hg[x] * density;
                stroke.tint_shade += cd[x] * density;
                stroke.tint_density += density;
            }
        }
    }
    {
        const auto runs = frameRuns(labels, count);
        for (int label = 1; label < count; ++label)
            if (index[label] >= 0)
                strokes[index[label]].outline.cut = runs[label];
    }
    return {std::move(index), std::move(strokes)};
}

cv::Mat edgeBranchPrint(const cv::Mat &edge_branch_marks, const cv::Mat &darkness,
                        const MarkColor &color, const json &ink_hue, float core_darkness,
                        double tint_blue, double tint_green, double caution, double resolution,
                        const MarkCheckpoint &check) {
    const cv::Size size = edge_branch_marks.size();
    const auto &[colour_darkness, hue_blue, hue_green, grey_density, colour_density] = color;
    const double blue = ink_hue.at("blue"), green = ink_hue.at("green"),
                 limit = (4 + 4 * caution) * ink_hue.at("spread").get<double>();
    cv::Mat cores = cv::Mat::zeros(size, CV_8U);
    check();
    parallelChunks(size.height, 64,
                   [&, &colour_darkness = colour_darkness, &hue_blue = hue_blue,
                    &hue_green = hue_green](int begin, int end) {
                       for (int y = begin; y < end; ++y) {
                           const auto *m = edge_branch_marks.ptr<std::uint8_t>(y);
                           const auto *d = darkness.ptr<float>(y),
                                      *cd = colour_darkness.ptr<float>(y),
                                      *hb = hue_blue.ptr<float>(y), *hg = hue_green.ptr<float>(y);
                           auto *core = cores.ptr<std::uint8_t>(y);
                           for (int x = 0; x < size.width; ++x)
                               core[x] = m[x] && d[x] >= core_darkness && cd[x] >= .5f &&
                                                 hueOffset(hb[x] - blue, hg[x] - green, tint_blue,
                                                           tint_green) <= limit
                                             ? 255
                                             : 0;
                       }
                   });
    cv::Mat labels, stats, centres;
    detail::connectedComponentsWithStats(cores, labels, stats, centres, 8);
    check();
    parallelChunks(size.height, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *label = labels.ptr<int>(y);
            auto *core = cores.ptr<std::uint8_t>(y);
            for (int x = 0; x < size.width; ++x)
                if (!label[x] ||
                    stats.at<int>(label[x], cv::CC_STAT_AREA) < 25 * resolution * resolution)
                    core[x] = 0;
        }
    });
    return reconstruct(edge_branch_marks, cores);
}
} // namespace

MarkLayers separateMarks(const cv::Mat &bgr, const cv::Mat &page, const PageResult &fit,
                         double caution, json &diagnostics, bool appearance,
                         const PipelineCallbacks &callbacks) {
    const MarkCheckpoint check(callbacks);
    check();
    caution = std::clamp(caution, 0., 1.);
    const cv::Size size = bgr.size();
    const double resolution = std::max(size.width, size.height) / 3000.;
    auto surface = measureMarkSurface(bgr, page, fit, resolution, check);
    auto &[light, paper, darkness, edge, noise, sigma] = surface;
    auto [marks, strong, typical_noise] = findMarks(darkness, noise, page, check);
    noise.release();

    auto discoloration = measurePaperDiscoloration(light, marks, page, resolution, check);
    auto color = measureMarkColor(light, paper, marks, resolution, check);
    auto &[colour_darkness, hue_blue, hue_green, grey_density, colour_density] = color;
    const cv::Scalar paper_colour = cv::mean(paper, page);
    cv::Mat encoded_paper = appearance ? encodedColour(paper) : cv::Mat();
    paper.release();
    const cv::Rect bounds = cv::boundingRect(page);
    const double page_size = std::min(bounds.width, bounds.height);
    const double band = std::max(6 * resolution, .01 * page_size), wide_band = .03 * page_size;
    check();
    cv::Mat outline_code = outlineCodes(page, band, wide_band, check);
    const cv::Mat edge_branch_marks =
        edgeBranchMarks(marks, strong, outline_code, page_size, resolution, check);
    strong.release();
    check();
    const double ink = inkDarkness(darkness, marks);
    auto shape = strokeShape(marks, darkness, resolution, check);

    const double core_share = .72 + .24 * (.5 - caution);
    const float core_darkness = static_cast<float>(std::max(core_share * ink, .45));
    cv::Mat cores = marks & (darkness >= core_darkness);
    double tint_blue = std::log(std::max(1e-4, paper_colour[0]) / std::max(1e-4, paper_colour[2])),
           tint_green = std::log(std::max(1e-4, paper_colour[1]) / std::max(1e-4, paper_colour[2]));
    if (std::hypot(tint_blue, tint_green) < .05 || tint_blue > -.03 ||
        std::abs(tint_green) > -tint_blue) {
        tint_blue = -.985;
        tint_green = -.174;
    }
    const double tint = std::hypot(tint_blue, tint_green);
    tint_blue /= tint;
    tint_green /= tint;
    auto [unlike, vivid, ink_hue] =
        foreignColour(cores, marks, color, tint_blue, tint_green, caution, resolution, check);
    colour_density.release();
    {
        cv::Mat labels, stats, centroids;
        detail::connectedComponentsWithStats(cores, labels, stats, centroids, 8);
        const int large = static_cast<int>(std::lround(25 * resolution * resolution));
        cv::Mat big = cv::Mat::zeros(size, CV_8U);
        check();
        parallelChunks(size.height, 64, [&](int begin, int end) {
            for (int y = begin; y < end; ++y) {
                const auto *label = labels.ptr<int>(y);
                auto *b = big.ptr<std::uint8_t>(y);
                for (int x = 0; x < size.width; ++x)
                    b[x] = label[x] && stats.at<int>(label[x], cv::CC_STAT_AREA) >= large ? 255 : 0;
            }
        });
        cv::Mat near;
        detail::dilate(big, near, disc(15 * resolution));
        cores = big | (cores & near);
    }
    check();
    cv::Mat line_numbers = staffLines(fit, size);
    cv::Mat lines = (line_numbers > 0) & marks;
    const cv::Mat ruled = verticalRules(bgr, fit, resolution) & marks & ~unlike;
    cv::Mat near_outline;
    cv::bitwise_and(outline_code, cv::Scalar(kNear), near_outline);
    cv::Mat graphite = graphiteMarks(marks, unlike, vivid, line_numbers, cores, near_outline,
                                     shape.ridge, shape.half_width, darkness, colour_darkness,
                                     hue_blue, ink, caution, resolution);
    line_numbers.release();
    near_outline.release();
    vivid.release();
    graphite &= ~ruled;
    cores &= ~graphite;
    const double unit = std::max(1., resolution);
    cv::Mat crisp = ridgeCrispness(shape, edge, darkness, unit, check);
    cv::Mat print_pixels;
    {
        cv::Mat solid = cores & (shape.half_width >= static_cast<float>(2 * unit));
        std::vector<double> widths;
        for (int y = 0; y < size.height; y += 2) {
            const auto *r = shape.ridge.ptr<std::uint8_t>(y), *l = lines.ptr<std::uint8_t>(y);
            const auto *w = shape.half_width.ptr<float>(y);
            for (int x = 0; x < size.width; ++x)
                if (r[x] && l[x])
                    widths.push_back(w[x]);
        }
        const double line_half =
            widths.size() >= 50 ? clampedRankQuantileOrNaN(std::move(widths), .5) : 0.;
        print_pixels = solid | (lines & (shape.half_width <= static_cast<float>(1.4 * line_half)));
    }
    const auto print_reference = printReference(shape, print_pixels, darkness, crisp, unit, check);
    print_pixels.release();
    const cv::Mat score = printScore(shape, darkness, crisp, print_reference);
    cv::Mat soft;
    {
        const float least = static_cast<float>(-1.5);
        cv::Mat firm;
        detail::dilate(shape.ridge & (score < least), soft, disc(2 * resolution));
        detail::dilate(shape.ridge & (score >= least), firm, disc(2 * resolution));
        soft &= ~firm;
    }
    cv::Mat seeds = (cores & ~soft) | lines | ruled;
    cv::Mat certain = reconstruct(
        (marks & ~unlike & ~graphite & ~soft & (darkness >= static_cast<float>(.6 * ink))) | lines |
            ruled,
        seeds);
    cores.release();
    lines.release();
    seeds.release();

    const auto ranks = printRanks(shape, certain, darkness, resolution, check);
    check();
    cv::Mat stroke_rank = cv::Mat::zeros(size, CV_32F);
    parallelChunks(size.height, 64, [&, &darkness = darkness](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *r = shape.ridge.ptr<std::uint8_t>(y);
            const auto *w = shape.half_width.ptr<float>(y), *d = darkness.ptr<float>(y);
            auto *s = stroke_rank.ptr<float>(y);
            for (int x = 0; x < size.width; ++x)
                if (r[x])
                    s[x] = ranks.rank(w[x], d[x], x, y);
        }
    });
    detail::dilate(stroke_rank, stroke_rank, disc(2 * resolution));

    const float grow_rank = static_cast<float>(.02 + .08 * (1 - caution));
    cv::Mat printed = reconstruct(
        (marks & ~unlike & ~graphite & ~soft & (stroke_rank >= grow_rank)) | certain, certain);
    stroke_rank.release();
    certain.release();
    {
        cv::Mat near;
        detail::dilate(printed, near, disc(2.5 * resolution));
        printed |= near & marks & ~unlike & ~graphite;
        printed |= enclosed(marks & ~unlike & ~graphite & ~printed, printed);
    }
    const auto print_levels = printReference(shape, printed, darkness, crisp, unit, check).peak;
    crisp.release();
    double pen = 3 * resolution;
    {
        std::vector<double> widths;
        for (int y = 0; y < size.height; y += 2) {
            const auto *r = shape.ridge.ptr<std::uint8_t>(y), *p = printed.ptr<std::uint8_t>(y);
            const auto *w = shape.half_width.ptr<float>(y);
            for (int x = 0; x < size.width; x += 2)
                if (r[x] && p[x])
                    widths.push_back(2 * w[x]);
        }
        if (widths.size() > 100)
            pen = clampedRankQuantileOrNaN(std::move(widths), .5);
    }
    std::vector<FoundStamp> stamps;
    cv::Mat stamp_ink = cv::Mat::zeros(size, CV_8U);
    if (!ink_hue.is_null()) {
        std::vector<double> crisps(print_reference.crisp.begin(), print_reference.crisp.end());
        cv::Mat beside;
        detail::dilate(printed, beside, disc(2 * resolution));
        StampEvidence evidence{bgr,
                               marks & ~beside,
                               darkness,
                               colour_darkness,
                               hue_blue,
                               hue_green,
                               edge,
                               ink_hue.at("blue").get<double>(),
                               ink_hue.at("green").get<double>(),
                               (4 + 4 * caution) * ink_hue.at("spread").get<double>(),
                               pen,
                               print_reference.known ? clampedRankQuantileOrNaN(crisps, .5) : .3};
        stamps = findStamps(evidence);
        for (const auto &stamp : stamps)
            stamp_ink(stamp.box) |= stamp.mask;
        detail::dilate(stamp_ink, stamp_ink, cv::Mat::ones(3, 3, CV_8U));
        stamp_ink &= marks & ~printed;
        printed &= ~stamp_ink;
        unlike &= ~stamp_ink;
        marks &= ~stamp_ink;
    }
    const auto hues = printHues(shape.ridge, printed, color, check);

    auto stroke_labels = strokeLabels(marks, unlike, graphite, printed, resolution, check);
    cv::Mat not_printed = ~printed, to_print;
    cv::distanceTransform(not_printed, to_print, cv::DIST_L2, 5);
    not_printed.release();
    check();
    cv::Mat contrast;
    detail::morphologyEx(darkness, contrast, cv::MORPH_OPEN, disc(6 * resolution));
    contrast = darkness - contrast;
    const auto &[block, discoloured_blue, discoloured_green] = discoloration;
    const cv::Mat discoloured_along = discoloured_blue * tint_blue + discoloured_green * tint_green;
    cv::Mat deepest_along;
    detail::dilate(discoloured_along, deepest_along, cv::Mat::ones(7, 7, CV_8U));
    check();
    auto [index, strokes] =
        measureStrokes(stroke_labels, shape, darkness, to_print, edge, color, discoloration,
                       deepest_along, outline_code, ranks, score, contrast, resolution, check);
    to_print.release();
    edge.release();
    shape.half_width.release();
    grey_density.release();
    shape.ridge.release();
    shape.half.release();
    outline_code.release();
    const StrokeReference reference{caution,
                                    resolution,
                                    sigma,
                                    typical_noise,
                                    page_size,
                                    ranks.width_unit,
                                    ranks.lowest,
                                    hues.blue,
                                    hues.green,
                                    hues.spread,
                                    tint_blue,
                                    tint_green,
                                    discoloured_blue,
                                    discoloured_green,
                                    discoloured_along,
                                    print_levels,
                                    pen};
    auto classification = classifyStrokes(strokes, index, stroke_labels.neutral_count,
                                          stroke_labels.grey_start, reference, check);
    auto &[verdict, sure, handwritten_strokes, by_colour, by_graphite, doubtful_strokes,
           discoloured, coloured_print, stroke_report, ambiguous_strokes] = classification;
    cv::Mat &labels = stroke_labels.labels;
    cv::Mat ambiguous_print(size, CV_8U, cv::Scalar(0));
    check();
    parallelChunks(
        size.height, 64,
        [&, &verdict = verdict, &ambiguous_strokes = ambiguous_strokes](int begin, int end) {
            for (int y = begin; y < end; ++y) {
                const auto *label = labels.ptr<int>(y);
                auto *out = ambiguous_print.ptr<std::uint8_t>(y);
                for (int x = 0; x < size.width; ++x)
                    out[x] = ambiguous_strokes[label[x]] && (verdict[label[x]] == kHandwriting ||
                                                             verdict[label[x]] == kPrint)
                                 ? 255
                                 : 0;
            }
        });
    std::vector<Stroke>().swap(strokes);
    cv::Mat confidence;
    cv::Mat handwriting = assembleMarkMasks(labels, verdict, classification.sure, printed,
                                            confidence, resolution, check);

    if (!edge_branch_marks.empty() && !ink_hue.is_null())
        printed |= edgeBranchPrint(edge_branch_marks, darkness, color, ink_hue, core_darkness,
                                   tint_blue, tint_green, caution, resolution, check);

    check();
    diagnostics["marks"] = {{"handwriting_caution", caution},
                            {"blur_sigma", sigma},
                            {"paper_noise", typical_noise},
                            {"ink_darkness", ink},
                            {"core_darkness", core_darkness},
                            {"ink_hue", ink_hue},
                            {"handwritten_strokes", handwritten_strokes},
                            {"handwritten_by_colour", by_colour},
                            {"handwritten_as_graphite", by_graphite},
                            {"doubtful_strokes_kept_as_print", doubtful_strokes},
                            {"discoloured_paper_strokes", discoloured},
                            {"handwriting", stroke_report}};
    diagnostics["marks"]["ambiguous_print_pixels"] = cv::countNonZero(ambiguous_print);
    diagnostics["marks"]["stamps"] = stamps.size();
    diagnostics["marks"]["coloured_print"] = classification.coloured_print;
    handwriting &= ~stamp_ink & ~ruled;
    printed &= ~stamp_ink;
    confidence.setTo(255, printed & (confidence == 0));
    for (const auto &stamp : stamps)
        confidence(stamp.box).setTo(cv::saturate_cast<std::uint8_t>(255 * stamp.confidence),
                                    stamp_ink(stamp.box));
    return {printed,   handwriting,           std::move(encoded_paper), ambiguous_print,
            stamp_ink, std::move(confidence), std::move(stamps)};
}
} // namespace dewarper::detail
