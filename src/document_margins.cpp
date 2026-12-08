#include "dewarper/document_margins.hpp"
#include "connected_components.hpp"
#include "statistics.hpp"
#include "document_analysis.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

namespace dewarper {
namespace {
using Points = std::vector<cv::Point2d>;

struct TextRow {
    cv::Point2d left, right;
    std::size_t glyphs = 0;
    double height = 0.;
    double width() const { return right.x - left.x; }
    bool long_row(int image_width) const {
        return glyphs >= 12 && right.x + 1. - left.x >= image_width * .17;
    }
};
cv::Point2d rowEnd(const TextRow &row, bool right_side) {
    return right_side ? row.right : row.left;
}

void appendTextRow(const std::vector<cv::Rect> &row, double height, bool allow_split,
                   int image_width, std::vector<TextRow> &result) {
    if (row.size() < 8)
        return;
    const double first = row.front().x, last = row.back().br().x;
    if (last - first < image_width * .08)
        return;
    const auto along = [&](const cv::Rect &box) {
        return (box.x + box.width * .5 - first) / (last - first);
    };
    cv::Matx33d matrix = cv::Matx33d::zeros();
    cv::Vec3d rhs(0., 0., 0.), coefficients;
    for (const auto &box : row) {
        const double x = along(box);
        const cv::Vec3d basis(1., x, x * x);
        matrix += basis * basis.t();
        rhs += basis * (box.br().y - 1.);
    }
    if (!cv::solve(matrix, rhs, coefficients, cv::DECOMP_SVD))
        return;
    if (std::abs(coefficients[1]) > (last - first) * .25 ||
        std::abs(coefficients[2]) > (last - first) * .15)
        return;
    std::vector<double> deviations;
    int ordinary_height = 0;
    for (const auto &box : row) {
        const double x = along(box);
        deviations.push_back(std::abs(box.br().y - 1. - coefficients.dot({1., x, x * x})));
        ordinary_height += box.height >= height * .5 && box.height <= height * 2.;
    }
    if (ordinary_height < row.size() * .85)
        return;
    if (detail::rankQuantileOrZero(deviations, .80) > height * .65 ||
        detail::rankQuantileOrZero(deviations, .95) > height * 1.1) {
        if (!allow_split || row.size() < 24)
            return;
        std::vector<double> levels;
        for (const auto &box : row) {
            const double x = along(box);
            levels.push_back(box.br().y - 1. - coefficients.dot({1., x, x * x}));
        }
        const double low = *std::min_element(levels.begin(), levels.end());
        const double high = *std::max_element(levels.begin(), levels.end());
        if (high - low > height * 25.)
            return;
        const int bins = static_cast<int>(std::ceil(high - low)) + 1;
        cv::Mat histogram(1, bins, CV_64F, cv::Scalar(0.));
        for (double level : levels)
            histogram.at<double>(0, cvRound(level - low)) += 1.;
        cv::GaussianBlur(histogram, histogram, {0, 0}, std::max(1.2, height * .18));
        std::vector<int> peaks;
        const int separation = std::max(4, cvRound(height * .7));
        for (int index = 0; index < bins; ++index) {
            bool maximum = true;
            for (int other = std::max(0, index - separation);
                 other <= std::min(bins - 1, index + separation); ++other)
                if (histogram.at<double>(0, other) > histogram.at<double>(0, index)) {
                    maximum = false;
                    break;
                }
            if (maximum && histogram.at<double>(0, index) >= .8)
                peaks.push_back(index);
        }
        for (int peak : peaks) {
            std::vector<cv::Rect> separated;
            for (std::size_t i = 0; i < row.size(); ++i)
                if (std::abs(levels[i] - low - peak) <= height * .6)
                    separated.push_back(row[i]);
            appendTextRow(separated, height, false, image_width, result);
        }
        return;
    }
    result.push_back({{first, row.front().br().y - 1.},
                      {last - 1., row.back().br().y - 1.},
                      row.size(),
                      height});
}

std::vector<TextRow> layoutRows(const cv::Mat &gray, const cv::Mat &mask,
                                const cv::Mat &prepared_contrast) {
    cv::Mat ink, interior, labels, statistics, centers;
    cv::compare(prepared_contrast.empty() ? detail::textContrast(gray) : prepared_contrast, 16.,
                ink, cv::CMP_GT);
    cv::erode(mask, interior, cv::Mat::ones(13, 13, CV_8U));
    ink.setTo(0, interior == 0);
    const int count = cv::connectedComponentsWithStats(ink, labels, statistics, centers);
    std::vector<cv::Rect> boxes;
    for (int label = 1; label < count; ++label) {
        const cv::Rect box = detail::componentBox(statistics, label);
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        if (box.height >= 5 && box.height < gray.rows * .04 && box.width >= 2 &&
            box.width >= box.height * .1 && box.width < gray.cols * .06 && area >= 8 &&
            area > box.area() * .08 && area < box.area() * .9)
            boxes.push_back(box);
    }
    std::sort(boxes.begin(), boxes.end(), [](auto a, auto b) { return a.x < b.x; });
    int maximum_height = 0;
    for (const auto &box : boxes)
        maximum_height = std::max(maximum_height, box.height);
    const auto groups = detail::glyphRowGroups(
        boxes, gray.rows, [&](const cv::Rect &box) { return box.width + 5 * maximum_height; },
        [](const cv::Rect &a, const cv::Rect &b) {
            return b.x - a.br().x > 5 * std::max(a.height, b.height);
        });
    std::vector<TextRow> result;
    for (const auto &group : groups) {
        std::vector<double> heights;
        for (const auto &box : group)
            heights.push_back(box.height);
        const double height = detail::rankQuantileOrZero(heights, .5);
        std::vector<cv::Rect> row;
        for (const auto &box : group) {
            if (!row.empty() && box.x - row.back().br().x > height * 5.) {
                appendTextRow(row, height, true, gray.cols, result);
                row.clear();
            }
            row.push_back(box);
        }
        appendTextRow(row, height, true, gray.cols, result);
    }
    std::sort(result.begin(), result.end(),
              [](const auto &a, const auto &b) { return a.left.y < b.left.y; });
    return result;
}

std::vector<std::size_t> strongestMarginColumn(const std::vector<TextRow> &rows,
                                               const std::vector<bool> &used, bool right_side,
                                               int image_height, double tolerance) {
    std::vector<std::size_t> best;
    double best_span = 0.;
    for (std::size_t first = 0; first < rows.size(); ++first) {
        if (used[first])
            continue;
        const auto start = rowEnd(rows[first], right_side);
        for (std::size_t last = first + 1; last < rows.size(); ++last) {
            if (used[last])
                continue;
            const auto end = rowEnd(rows[last], right_side);
            if (end.y - start.y < image_height * .12)
                continue;
            const double slope = (end.x - start.x) / (end.y - start.y);
            if (std::abs(slope) > .25)
                continue;
            std::vector<std::size_t> consensus;
            const double column_width = std::max(rows[first].width(), rows[last].width());
            int eligible = 0;
            for (std::size_t i = 0; i < rows.size(); ++i) {
                if (used[i] || (!right_side && rows[i].width() < column_width * .65))
                    continue;
                const auto point = rowEnd(rows[i], right_side);
                const double distance = std::abs(point.x - start.x - slope * (point.y - start.y));
                bool same_column = distance < rows[i].width() * .24;
                if (right_side) {
                    const double fraction = (rows[i].left.y - rows[first].left.y) /
                                            (rows[last].left.y - rows[first].left.y);
                    const double expected_left =
                        rows[first].left.x + fraction * (rows[last].left.x - rows[first].left.x);
                    same_column = std::abs(rows[i].left.x - expected_left) <
                                  std::max(tolerance * 2., column_width * .12);
                }
                if (same_column) {
                    ++eligible;
                    if (distance < tolerance)
                        consensus.push_back(i);
                }
            }
            const double fraction = right_side ? .65 : .45;
            if (consensus.size() < 5 || consensus.size() < eligible * fraction)
                continue;
            const auto top = rowEnd(rows[consensus.front()], right_side);
            const auto bottom = rowEnd(rows[consensus.back()], right_side);
            const double span = bottom.y - top.y;
            if (span < image_height * .15)
                continue;
            int top_count = 0, bottom_count = 0;
            for (auto i : consensus) {
                const auto point = rowEnd(rows[i], right_side);
                top_count += point.y <= top.y + span * .35;
                bottom_count += point.y >= bottom.y - span * .35;
            }
            if (top_count < 2 || bottom_count < 2)
                continue;
            if (consensus.size() > best.size() ||
                (consensus.size() == best.size() && span > best_span)) {
                best = std::move(consensus);
                best_span = span;
            }
        }
    }
    return best;
}

bool consistentlySeparated(const Points &points, const Points &primary_margin) {
    std::vector<double> separations;
    for (const auto &point : points) {
        auto next = std::lower_bound(primary_margin.begin(), primary_margin.end(), point.y,
                                     [](const auto &entry, double y) { return entry.y < y; });
        if (next == primary_margin.begin())
            ++next;
        if (next == primary_margin.end())
            --next;
        const auto previous = next - 1;
        const double dy = next->y - previous->y;
        const double fraction = std::abs(dy) > 1e-9 ? (point.y - previous->y) / dy : 0.;
        const double primary_x = previous->x + fraction * (next->x - previous->x);
        separations.push_back(point.x - primary_x);
    }
    const double typical_separation = std::abs(detail::rankQuantileOrZero(separations, .5));
    return !(detail::rankQuantileOrZero(separations, .9) -
                 detail::rankQuantileOrZero(separations, .1) >
             std::max(3., typical_separation * .04));
}

std::vector<std::vector<std::size_t>> shortBlocks(const std::vector<TextRow> &rows,
                                                  const std::vector<bool> &excluded) {
    const auto baseline = [&](std::size_t i) { return (rows[i].left.y + rows[i].right.y) * .5; };
    std::vector<int> next(rows.size(), -1), previous(rows.size(), -1);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        int nearest = -1;
        for (std::size_t j = 0; j < rows.size(); ++j) {
            const double overlap = std::min(rows[i].right.x, rows[j].right.x) -
                                   std::max(rows[i].left.x, rows[j].left.x);
            if (baseline(j) <= baseline(i) + rows[i].height * .5 ||
                overlap < std::min(rows[i].width(), rows[j].width()) * .5)
                continue;
            if (nearest < 0 || baseline(j) < baseline(nearest))
                nearest = static_cast<int>(j);
        }
        if (nearest < 0 || previous[nearest] >= 0 ||
            baseline(nearest) - baseline(i) > std::max(rows[i].height, rows[nearest].height) * 3.5)
            continue;
        next[i] = nearest;
        previous[nearest] = static_cast<int>(i);
    }
    std::vector<std::vector<std::size_t>> blocks;
    for (std::size_t first = 0; first < rows.size(); ++first) {
        if (previous[first] >= 0)
            continue;
        std::vector<std::size_t> block;
        for (int i = static_cast<int>(first); i >= 0; i = next[i]) {
            if (!excluded[i])
                block.push_back(i);
            if ((excluded[i] || next[i] < 0) && !block.empty()) {
                if (block.size() >= 3)
                    blocks.push_back(block);
                block.clear();
            }
        }
    }
    return blocks;
}

std::vector<std::size_t> alignedRun(const std::vector<TextRow> &rows,
                                    const std::vector<std::size_t> &block, bool right_side,
                                    double row_slope, double tolerance, double minimum_span) {
    std::vector<std::size_t> best;
    double best_error = 0.;
    for (std::size_t first = 0; first + 2 < block.size(); ++first)
        for (std::size_t last = first + 2; last < block.size(); ++last) {
            const std::size_t count = last - first + 1;
            if (count < best.size() ||
                rowEnd(rows[block[last]], right_side).y - rowEnd(rows[block[first]], right_side).y <
                    minimum_span)
                continue;
            cv::Point2d center(0., 0.);
            for (std::size_t k = first; k <= last; ++k)
                center += rowEnd(rows[block[k]], right_side) / double(count);
            double moment = 0., spread = 0.;
            for (std::size_t k = first; k <= last; ++k) {
                const auto offset = rowEnd(rows[block[k]], right_side) - center;
                moment += offset.x * offset.y;
                spread += offset.y * offset.y;
            }
            if (spread <= 0.)
                continue;
            const double slope = moment / spread;
            if (std::abs(std::atan(slope) + std::atan(row_slope)) > 6. * CV_PI / 180.)
                continue;
            double error = 0.;
            for (std::size_t k = first; k <= last; ++k) {
                const auto offset = rowEnd(rows[block[k]], right_side) - center;
                error = std::max(error, std::abs(offset.x - slope * offset.y));
            }
            if (error > tolerance || (count == best.size() && error >= best_error))
                continue;
            best.assign(block.begin() + first, block.begin() + last + 1);
            best_error = error;
        }
    return best;
}

std::vector<DocumentReferenceLine> alignedBlockGuides(const std::vector<TextRow> &rows,
                                                      const std::vector<bool> &excluded,
                                                      int image_height) {
    std::vector<DocumentReferenceLine> result;
    int number = 0;
    for (const auto &block : shortBlocks(rows, excluded)) {
        std::vector<double> slopes, heights;
        for (auto i : block) {
            slopes.push_back((rows[i].right.y - rows[i].left.y) / std::max(1., rows[i].width()));
            heights.push_back(rows[i].height);
        }
        const double tolerance = std::max(1.25, detail::rankQuantileOrZero(heights, .5) * .07);
        bool found = false;
        for (bool right_side : {false, true}) {
            const auto run =
                alignedRun(rows, block, right_side, detail::rankQuantileOrZero(slopes, .5),
                           tolerance, image_height * .02);
            if (run.empty())
                continue;
            Points points;
            for (auto i : run)
                points.push_back(rowEnd(rows[i], right_side));
            result.push_back(
                {"aligned_block_" + std::to_string(number + 1) + (right_side ? "_right" : "_left"),
                 0, std::move(points)});
            found = true;
        }
        number += found;
    }
    return result;
}
} // namespace

std::vector<DocumentReferenceLine>
textBlockMarginGuides(const cv::Mat &gray, const cv::Mat &page_mask, const cv::Mat &text_contrast,
                      std::vector<DocumentReferenceLine> *aligned_blocks) {
    const auto rows = layoutRows(gray, page_mask, text_contrast);
    std::vector<DocumentReferenceLine> result;
    const double tolerance = std::max(3., gray.cols * .004);
    std::vector<bool> in_margin(rows.size());
    for (bool right_side : {false, true}) {
        std::vector<bool> used(rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i)
            used[i] = !rows[i].long_row(gray.cols);
        Points primary_margin;
        for (int column = 0; column < 4; ++column) {
            const auto best = strongestMarginColumn(rows, used, right_side, gray.rows, tolerance);
            if (best.empty())
                break;
            Points points;
            for (auto i : best) {
                used[i] = true;
                points.push_back(rowEnd(rows[i], right_side));
            }
            if (!primary_margin.empty() && points.size() < 12 &&
                !consistentlySeparated(points, primary_margin))
                continue;
            if (primary_margin.empty())
                primary_margin = points;
            for (auto i : best)
                in_margin[i] = true;
            result.push_back({std::string("text_block_") + (right_side ? "right_" : "left_") +
                                  std::to_string(column + 1),
                              0, std::move(points)});
        }
    }
    if (aligned_blocks)
        *aligned_blocks = alignedBlockGuides(rows, in_margin, gray.rows);
    return result;
}
} // namespace dewarper
