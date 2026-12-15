#include "dewarper/staff_redraw.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>

namespace fs = std::filesystem;
using namespace dewarper;

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}

double lineY(int staff, int line, double x) {
    return 300 + staff * 420 + line * 24 + 18 * std::sin(x / 700.);
}
} // namespace

int main(int argc, char **argv) {
    try {
        const fs::path folder =
            argc > 1 ? fs::u8path(argv[1]) : fs::temp_directory_path() / "dewarper-staff-redraw";
        fs::create_directories(folder);
        const cv::Size size(2000, 1400);
        const cv::Scalar paper(196, 214, 226), ink(52, 50, 48);
        cv::Mat clean(size, CV_8UC3, paper), ink_mask = cv::Mat::zeros(size, CV_8U);
        std::vector<StaffTrace> staves;
        for (int staff = 0; staff < 3; ++staff) {
            StaffTrace trace;
            for (int x = 150; x <= 1850; x += 40) {
                trace.x.push_back(x);
                std::array<double, 5> row;
                for (int k = 0; k < 5; ++k)
                    row[k] = lineY(staff, k, x) + .3 * std::sin(x / 37. + k);
                trace.y.push_back(row);
            }
            trace.left = cv::Point2d(150, lineY(staff, 2, 150));
            trace.right = cv::Point2d(1850, lineY(staff, 2, 1850));
            staves.push_back(std::move(trace));
            for (int k = 0; k < 5; ++k) {
                std::vector<cv::Point> curve;
                for (int x = 150; x <= 1850; ++x)
                    curve.emplace_back(x * 16,
                                       static_cast<int>(std::lround(lineY(staff, k, x) * 16)));
                cv::polylines(ink_mask, curve, false, 255, 3, cv::LINE_AA, 4);
            }
            const int x = 1000;
            cv::line(ink_mask, {x * 16, static_cast<int>(lineY(staff, 0, x) * 16)},
                     {x * 16, static_cast<int>(lineY(staff, 4, x) * 16)}, 255, 4, cv::LINE_AA, 4);
        }
        const auto torn = [&](int x) {
            return cv::Point(x, static_cast<int>(std::lround(lineY(2, 0, x))));
        };
        cv::line(ink_mask, torn(1240), torn(1500), 0, 9);
        for (const int x : {300, 700, 1700})
            for (const int y : {520, 568, 616})
                cv::line(ink_mask, {x * 16, y * 16}, {(x + 40) * 16, y * 16}, 255, 3, cv::LINE_AA,
                         4);
        for (int y = 0; y < size.height; ++y)
            for (int x = 0; x < size.width; ++x) {
                const double a = ink_mask.at<std::uint8_t>(y, x) / 255.;
                auto &pixel = clean.at<cv::Vec3b>(y, x);
                for (int c = 0; c < 3; ++c)
                    pixel[c] = cv::saturate_cast<std::uint8_t>(paper[c] * (1 - a) + ink[c] * a);
            }
        cv::Mat removed = cv::Mat::zeros(size, CV_8U);
        cv::ellipse(removed, {700, 760}, {130, 70}, 20, 0, 360, 255, cv::FILLED);
        cv::ellipse(removed, {1000, 366}, {40, 22}, 0, 0, 360, 255, cv::FILLED);
        cv::Mat unbacked = cv::Mat::zeros(size, CV_8U);
        cv::ellipse(unbacked, {1300, 560}, {120, 60}, 0, 0, 360, 255, cv::FILLED);
        cv::ellipse(unbacked, torn(1240), {40, 7}, 0, 0, 360, 255, cv::FILLED);
        removed |= unbacked;
        StaffTrace phantom;
        for (int x = 150; x <= 1850; x += 40) {
            phantom.x.push_back(x);
            phantom.y.push_back({520., 544., 568., 592., 616.});
        }
        staves.push_back(phantom);
        cv::Mat photo = clean.clone();
        photo.setTo(cv::Scalar(120, 125, 130), removed);
        const auto redrawn = redrawStaffLines(photo, staves, removed);
        require(!cv::countNonZero(redrawn.coverage & unbacked),
                "lines drawn where the image shows none on both sides");
        require(redrawn.coverage.size() == size && redrawn.colour.size() == size,
                "redrawn lines must cover the image");
        const int across = static_cast<int>(lineY(1, 2, 400));
        const double drawn_width = cv::sum(ink_mask(cv::Rect(400, across - 8, 1, 17)))[0] / 255.;
        require(std::abs(redrawn.thickness - drawn_width) <= 1.,
                "line thickness measured: " + std::to_string(redrawn.thickness));
        require(cv::countNonZero(redrawn.coverage & ~removed) == 0,
                "lines redrawn outside the removed area");
        cv::Mat truth = (ink_mask >= 128) & removed, drawn = redrawn.coverage >= 128;
        const double overlap =
            double(cv::countNonZero(truth & drawn)) / std::max(1, cv::countNonZero(truth | drawn));
        require(overlap > .7, "redrawn ink matches the lines: " + std::to_string(overlap));
        cv::Mat restored = photo.clone();
        restored.setTo(paper, removed);
        for (int y = 0; y < size.height; ++y)
            for (int x = 0; x < size.width; ++x)
                if (const double a = redrawn.coverage.at<std::uint8_t>(y, x) / 255.) {
                    auto &pixel = restored.at<cv::Vec3b>(y, x);
                    const auto &colour = redrawn.colour.at<cv::Vec3b>(y, x);
                    for (int c = 0; c < 3; ++c)
                        pixel[c] =
                            cv::saturate_cast<std::uint8_t>(pixel[c] * (1 - a) + colour[c] * a);
                }
        cv::Mat difference;
        cv::absdiff(restored, clean, difference);
        cv::cvtColor(difference, difference, cv::COLOR_BGR2GRAY);
        const double error = cv::mean(difference, removed)[0];
        cv::imwrite((folder / "redrawn.png").string(), restored);
        require(error < 12, "restored staff differs from the clean page: " + std::to_string(error));
        cv::Mat barline = cv::Mat::zeros(size, CV_8U);
        cv::rectangle(barline, {997, 344}, {1003, 388}, 255, cv::FILLED);
        barline &= removed & (ink_mask >= 128);
        const double bar_kept =
            double(cv::countNonZero(barline & drawn)) / std::max(1, cv::countNonZero(barline));
        require(bar_kept > .7, "barline redrawn: " + std::to_string(bar_kept));
        const auto untouched = redrawStaffLines(photo, staves, cv::Mat::zeros(size, CV_8U));
        require(!cv::countNonZero(untouched.coverage), "nothing removed, nothing redrawn");
        Document document;
        document.analysis_bgr = photo;
        cv::cvtColor(photo, document.gray, cv::COLOR_BGR2GRAY);
        document.analysis_scale = .6;
        document.pages.emplace_back().staves = staves;
        const auto scaled = redrawStaffLines(document, 0, removed);
        require(cv::countNonZero((scaled.coverage >= 128) & truth) >=
                    .9 * cv::countNonZero(drawn & truth),
                "staves of a reduced analysis image land on its lines");
        require(!cv::countNonZero(scaled.coverage & unbacked),
                "reduced analysis image drawn where it shows no lines");
        cv::Mat sheet(400, 400, CV_8UC3, paper), type = cv::Mat::zeros(sheet.size(), CV_8U);
        for (int x = 40; x < 360; x += 30)
            cv::rectangle(type, {x, 60}, {x + 10, 340}, 255, cv::FILLED);
        sheet.setTo(ink, type);
        cv::Mat crayon = cv::Mat::zeros(sheet.size(), CV_8U);
        cv::circle(crayon, {200, 200}, 70, 255, cv::FILLED);
        for (int y = 0; y < sheet.rows; ++y)
            for (int x = 0; x < sheet.cols; ++x)
                if (crayon.at<std::uint8_t>(y, x)) {
                    auto &pixel = sheet.at<cv::Vec3b>(y, x);
                    pixel = {pixel[0], static_cast<std::uint8_t>(.6 * pixel[1]),
                             static_cast<std::uint8_t>(.4 * pixel[2])};
                }
        restorePrintColour(sheet, cv::Mat(sheet.size(), CV_8UC3, paper), type, crayon);
        int worst = 0;
        for (int y = 0; y < sheet.rows; ++y)
            for (int x = 0; x < sheet.cols; ++x)
                if (type.at<std::uint8_t>(y, x) && crayon.at<std::uint8_t>(y, x))
                    for (int c = 0; c < 3; ++c)
                        worst = std::max(worst, std::abs(sheet.at<cv::Vec3b>(y, x)[c] -
                                                         static_cast<int>(ink[c])));
        require(worst <= 6,
                "print under a coloured mark keeps the print colour: " + std::to_string(worst));
        std::cout << "staff redraw checks passed (overlap " << overlap << ", error " << error
                  << ")\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "staff redraw check failed: " << error.what() << '\n';
        return 1;
    }
}
