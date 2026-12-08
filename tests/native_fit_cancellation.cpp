#include "dewarper/document_detection.hpp"
#include "dewarper/document_alignment.hpp"
#include "dewarper/pipeline.hpp"
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <stdexcept>

namespace {
template <class Fit> void requireCancellation(const Fit &fit, int stop_after, const char *name) {
    int calls = 0;
    try {
        fit([&] {
            if (++calls >= stop_after)
                throw dewarper::OperationCancelled();
        });
    } catch (const dewarper::OperationCancelled &) {
        if (calls < stop_after)
            throw std::runtime_error("checkpoint count was lost");
        std::cout << name << ": cancellation propagated after " << calls << " checkpoints\n";
        return;
    }
    throw std::runtime_error(std::string(name) + ": cancelled fit returned a model");
}
} // namespace
int main() {
    using namespace dewarper;
    PageModel base(cv::Matx33d::eye(), {0, 0, 1}, 800, {500, 600}, 0, 0, 800);
    std::vector<std::vector<cv::Point2d>> rows;
    std::vector<cv::Point2d> points;
    std::vector<int> groups, axes;
    std::vector<StaffTrace> staves;
    for (int row = 0; row < 4; ++row) {
        const double y = -.5 + row / 3.;
        std::vector<cv::Point2d> line;
        StaffTrace staff;
        for (int column = 0; column < 101; ++column) {
            const double x = -.45 + .9 * column / 100.;
            const auto point = base.forward({x, y + .065 * x * x});
            line.push_back(point);
            points.push_back(point);
            groups.push_back(row);
            axes.push_back(1);
            staff.x.push_back(point.x);
            std::array<double, 5> ys;
            for (int index = 0; index < 5; ++index)
                ys[index] = point.y + index * 10.;
            staff.y.push_back(ys);
        }
        staff.left = cv::Point2d(staff.x.front(), staff.y.front()[2]);
        staff.right = cv::Point2d(staff.x.back(), staff.y.back()[2]);
        staff.confidence = 1.;
        staves.push_back(staff);
        rows.push_back(line);
    }
    requireCancellation(
        [&](const FitCheckpoint &check) {
            fitPage(staves, {1000, 1200}, false, std::nullopt, std::nullopt, check);
        },
        3, "broad music after initial seed fits");
    requireCancellation(
        [&](const FitCheckpoint &check) {
            fitRelief(base, points, groups, axes, {1000, 1200}, {}, {}, true, check);
        },
        2, "parallel relief candidates");
    requireCancellation(
        [&](const FitCheckpoint &check) {
            refineDocumentAlignment(base, rows, {1, 1, 1, 1}, {1000, 1200}, check);
        },
        3, "parallel document alignment candidates");
    cv::Mat text(900, 700, CV_8U, cv::Scalar(245));
    for (int y = 80; y < 850; y += 35)
        cv::putText(text, "Several printed lines provide document evidence", {40, y},
                    cv::FONT_HERSHEY_SIMPLEX, .6, cv::Scalar(25), 1, cv::LINE_AA);
    requireCancellation([&](const FitCheckpoint &check) { fitDocument(text, false, check); }, 2,
                        "document observation preparation");
    requireCancellation(
        [&](const FitCheckpoint &check) { fitDocumentPages(text, 1, false, check); }, 3,
        "document-pages forwarding");
    requireCancellation(
        [&](const FitCheckpoint &check) {
            fitDocumentRegion(text, {0, 0, text.cols, text.rows}, false, check);
        },
        3, "document-region forwarding");
}
