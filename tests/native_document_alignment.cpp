#include "dewarper/document_alignment.hpp"
#include <oneapi/tbb/task_arena.h>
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
int main() {
    PageModel base(cv::Matx33d::eye(), {0, 0, 1}, 800, {500, 600}, 0, 0, 800);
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
