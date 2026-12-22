#include "dewarper/staff_detection.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/core.hpp>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
void require(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}

cv::Mat raster(const std::vector<double> &tops, double spacing,
               const std::array<double, 5> &strengths) {
    cv::Mat image(3000, 720, CV_8U, cv::Scalar(245));
    for (size_t staff = 0; staff < tops.size(); ++staff) {
        for (int y = 0; y < image.rows; ++y) {
            double ink = 0;
            for (int line = 0; line < 5; ++line) {
                double distance = (y - tops[staff] - line * spacing) / .8;
                ink += strengths[line] * std::exp(-.5 * distance * distance);
            }
            for (int x = staff == 0 ? 180 : 100; x < 620; ++x)
                image.at<unsigned char>(y, x) = static_cast<unsigned char>(
                    std::clamp(image.at<unsigned char>(y, x) - ink, 0., 255.));
        }
    }
    return image;
}

void checkSpacing(const std::vector<double> &tops, double spacing,
                  const std::array<double, 5> &strengths) {
    auto staves = dewarper::detectStaves(raster(tops, spacing, strengths));
    require(staves.size() == tops.size(), "incorrect number of staves");
    for (size_t i = 0; i < staves.size(); ++i) {
        auto &staff = staves[i];
        require(std::abs(staff.spacing() - spacing) < .6, "aliased staff spacing");
        require(staff.left && std::abs(staff.left->x - (i ? 100 : 180)) < 4,
                "missing printed left endpoint or indentation");
        require(staff.right && std::abs(staff.right->x - 619) < 4,
                "missing printed right endpoint");
        for (const auto &row : staff.y)
            require(std::abs(row[2] - (tops[i] + spacing * 2)) < .6, "incorrect middle staff line");
    }
}

void checkMixedSizesAndRaisedFacingLeaf() {
    cv::Mat image(3000, 1988, CV_8U, cv::Scalar(245));
    auto drawStaff = [&](double center, double spacing, int left, int right, double slope) {
        for (int x = left; x <= right; ++x) {
            for (int line = 0; line < 5; ++line) {
                double line_y = center + (line - 2) * spacing + (x - left) * slope;
                for (int y = std::max(0, int(line_y) - 4);
                     y <= std::min(image.rows - 1, int(line_y) + 4); ++y) {
                    double distance = (y - line_y) / .8;
                    image.at<unsigned char>(y, x) = static_cast<unsigned char>(
                        std::max(0., image.at<unsigned char>(y, x) -
                                         180 * std::exp(-.5 * distance * distance)));
                }
            }
        }
    };
    const std::vector<double> centers{450,  550,  650,  800,  938,  1100,
                                      1315, 1470, 1640, 1870, 2025, 2190};
    for (size_t staff = 0; staff < centers.size(); ++staff)
        drawStaff(centers[staff], staff % 3 == 0 ? 8 : 13, staff < 3 ? 390 : 255, 1620, 0);
    drawStaff(1100, 13, 1670, 1987, -.4);
    drawStaff(1640, 13, 1670, 1987, .25);
    auto pages = dewarper::detectMusicPages(image);
    require(pages.size() == 1 && pages.front().size() == centers.size(),
            "mixed staff sizes or an upright facing leaf changed the main page family");
    for (size_t index = 0; index < centers.size(); ++index) {
        const auto &staff = pages.front()[index];
        require(staff.x.back() < 1645, "staff observations crossed onto an upright facing leaf");
        require(staff.left && std::abs(staff.left->x - (index < 3 ? 390 : 255)) < 4,
                "first-system indentation removed a genuine left endpoint");
        require(staff.right && std::abs(staff.right->x - 1620) < 4,
                "gutter isolation lost the main page's printed right endpoint");
    }
}

void checkDetachedStaff() {
    auto image =
        raster({17, 620, 870, 1170, 1480, 1750, 2010, 2310, 2550}, 10, {190, 190, 190, 190, 190});
    image(cv::Rect(440, 0, 280, 120)).setTo(245);
    require(dewarper::detectStaves(image).size() == 9,
            "large whitespace removed an isolated staff");
    auto band = image.rowRange(180, 420);
    band.setTo(174);
    require(dewarper::detectStaves(image).size() == 9, "flat panel mistaken for a second sheet");
    band.rowRange(0, 18).setTo(84);
    band.rowRange(222, 240).setTo(86);
    auto staves = dewarper::detectStaves(image);
    require(staves.size() == 8 && std::abs(staves.front().y.front()[2] - 640) < 1,
            "a loose leaf above the page was included in the fit");
    cv::flip(image, image, 0);
    staves = dewarper::detectStaves(image);
    require(staves.size() == 8 && std::abs(staves.back().y.front()[2] - 2359) < 1,
            "a loose leaf below the page was included in the fit");
}

void checkOverlappingLedgerAlias() {
    auto image = raster({960, 1100, 1300, 1500, 1700, 1900}, 8, {190, 190, 190, 190, 190});
    for (int line = 1; line <= 3; ++line)
        cv::line(image, {300, 960 - line * 8}, {550, 960 - line * 8}, cv::Scalar(55), 1);
    auto staves = dewarper::detectStaves(image);
    require(staves.size() == 6, "overlapping ledger-line alias became an extra staff");
}

void checkThickStaffCenters() {
    cv::Mat image(3000, 1800, CV_8U, cv::Scalar(255));
    constexpr int staff_count = 10;
    constexpr double spacing = 18.;
    auto bend = [](double x) { return 16 * std::pow((x - 900) / 700., 2); };
    for (int staff = 0; staff < staff_count; ++staff)
        for (int x = 180; x <= 1620; ++x)
            for (int line = 0; line < 5; ++line) {
                int center = cvRound(250 + staff * 220 + line * spacing + bend(x));
                cv::line(image, {x, center - 3}, {x, center + 3}, cv::Scalar(0));
            }
    auto staves = dewarper::detectStaves(image);
    require(staves.size() == staff_count, "thick rules changed the number of staves");
    std::vector<double> errors;
    for (size_t staff = 0; staff < staves.size(); ++staff)
        for (size_t sample = 0; sample < staves[staff].x.size(); ++sample)
            for (int line = 0; line < 5; ++line) {
                double measured = staves[staff].y[sample][line];
                if (std::isfinite(measured))
                    errors.push_back(std::abs(measured - 250 - staff * 220 - line * spacing -
                                              bend(staves[staff].x[sample])));
            }
    std::sort(errors.begin(), errors.end());
    require(errors[errors.size() * 9 / 10] < 1.,
            "thick staff measurements followed ink edges instead of line centers");
}

void checkRepeatedLedgerStack() {
    cv::Mat image(3000, 1800, CV_8U, cv::Scalar(255));
    for (int staff = 0; staff < 10; ++staff)
        for (int line = 0; line < 5; ++line) {
            const int y = 300 + staff * 230 + line * 18;
            cv::line(image, {180, y}, {1620, y}, cv::Scalar(0), 2);
        }
    for (int staff : {2, 4})
        for (int x = 450; x < 1620; x += 50)
            for (int line = 1; line <= 4; ++line) {
                const int y = 300 + staff * 230 - line * 18;
                cv::line(image, {x, y}, {std::min(x + 32, 1620), y}, cv::Scalar(0), 2);
            }
    auto staves = dewarper::detectStaves(image);
    require(staves.size() == 10,
            "repeated ledger-note stacks sharing only an outer line became extra staves");
}

void checkShortenedLowerSystems() {
    cv::Mat image(3000, 1988, CV_8U, cv::Scalar(245));
    for (int staff = 0; staff < 15; ++staff) {
        const int center = 500 + staff * 140;
        const int left = 300 - staff * 3;
        const int right = (staff < 10 ? 1660 : 1250) - staff * 3;
        for (int line = -2; line <= 2; ++line)
            cv::line(image, {left, center + line * 10}, {right, center + line * 10}, cv::Scalar(40),
                     1, cv::LINE_AA);
    }
    const auto staves = dewarper::detectStaves(image);
    require(staves.size() == 15, "shortened lower systems changed the staff family");
    for (size_t index = 0; index < staves.size(); ++index) {
        const double right = (index < 10 ? 1660. : 1250.) - index * 3.;
        require(staves[index].right && std::abs(staves[index].right->x - right) < 4,
                "shortened lower systems removed genuine printed right endpoints");
    }
}

void checkAlignedNotationGaps() {
    cv::Mat image(3000, 1988, CV_8U, cv::Scalar(245));
    for (int staff = 0; staff < 12; ++staff) {
        const int center = 500 + staff * 145;
        for (int line = -2; line <= 2; ++line)
            cv::line(image, {200, center + line * 10}, {1750, center + line * 10}, cv::Scalar(40),
                     1, cv::LINE_AA);
        if (staff == 1 || staff == 5 || staff == 9) {
            const int gap_center = 800 + center / 10;
            cv::rectangle(image, {gap_center - 35, center - 25}, {gap_center + 35, center + 25},
                          cv::Scalar(245), cv::FILLED);
        }
    }
    const auto pages = dewarper::detectMusicPages(image);
    require(pages.size() == 1 && pages.front().size() == 12,
            "aligned notation gaps divided one music page");
    for (const auto &staff : pages.front())
        require(staff.x.front() < 250 && staff.x.back() > 1700,
                "a false gutter truncated a continuous staff family");
}

void checkClusteredFacingLeafBridges() {
    cv::Mat image(3000, 1988, CV_8U, cv::Scalar(245));
    for (int staff = 0; staff < 12; ++staff) {
        int center = 500 + staff * 145;
        for (int line = -2; line <= 2; ++line)
            cv::line(image, {440, center + line * 10}, {1750, center + line * 10}, cv::Scalar(40),
                     1, cv::LINE_AA);
        if (staff >= 3 && staff <= 5) {
            double slope = .45 - (staff - 3) * .12;
            for (int line = -2; line <= 2; ++line) {
                double right_y = center + line * 10 - slope * 25;
                cv::line(image, {100, cvRound(right_y - slope * 295)}, {395, cvRound(right_y)},
                         cv::Scalar(40), 1, cv::LINE_AA);
            }
        }
    }
    auto staves = dewarper::detectStaves(image);
    require(staves.size() == 12, "clustered facing-leaf bridges changed the main staff count");
    for (const auto &staff : staves)
        require(staff.x.front() >= 420, "a local facing-leaf extension contaminated the page");
}

void checkStaffBridgingNarrowGutter() {
    cv::Mat image(3000, 1988, CV_8U, cv::Scalar(245));
    for (int staff = 0; staff < 6; ++staff) {
        const int left = 520 + staff * 300, right = 580 + staff * 300;
        for (int line = -2; line <= 2; ++line) {
            if (staff == 5) {
                cv::line(image, {100, right + line * 10}, {1850, right + line * 10}, cv::Scalar(40),
                         1, cv::LINE_AA);
                continue;
            }
            cv::line(image, {100, left + line * 10}, {640, left + line * 10}, cv::Scalar(40), 1,
                     cv::LINE_AA);
            cv::line(image, {690, right + line * 10}, {1850, right + line * 10}, cv::Scalar(40), 1,
                     cv::LINE_AA);
        }
    }
    const auto pages = dewarper::detectMusicPages(image, 1);
    require(pages.size() == 1 && pages.front().size() == 6,
            "a staff across a narrow gutter changed the page's staves");
    for (const auto &staff : pages.front())
        require(staff.x.front() > 650, "a staff ran across the gutter onto the facing page");
}

void checkFacingStavesAtTheSameHeights() {
    cv::Mat image(3000, 1988, CV_8U, cv::Scalar(245));
    const auto draw = [&](int centre, int from, int to) {
        for (int line = -2; line <= 2; ++line)
            cv::line(image, {from, centre + line * 10}, {to, centre + line * 10}, cv::Scalar(40), 1,
                     cv::LINE_AA);
    };
    for (int staff = 0; staff < 4; ++staff) {
        draw(520 + staff * 300, 100, 640);
        draw(580 + staff * 300, 690, 1850);
    }
    for (const int centre : {1750, 2050})
        draw(centre, 100, 1850);
    const auto pages = dewarper::detectMusicPages(image, 1);
    require(pages.size() == 1 && pages.front().size() == 6,
            "staves running across the gutter changed the page's staves");
    for (const auto &staff : pages.front())
        require(staff.x.front() > 650, "staves at the same heights joined the facing page");
}

void checkStavesStopAtFold() {
    cv::Mat image(3000, 1988, CV_8U, cv::Scalar(245));
    for (int staff = 0; staff < 6; ++staff)
        for (int line = -2; line <= 2; ++line) {
            const int y = 520 + staff * 300 + line * 10;
            cv::line(image, {100, y}, {1850, y}, cv::Scalar(40), 1, cv::LINE_AA);
        }
    dewarper::PageFold fold;
    fold.points = {{600., 0.}, {720., 2999.}};
    const auto pages = dewarper::detectMusicPages(image, 1, {fold});
    require(pages.size() == 1 && pages.front().size() == 6,
            "a fold through the staves changed the page's staves");
    for (const auto &staff : pages.front()) {
        require(fold.offset({staff.x.front(), staff.y.front()[2]}) > 0,
                "a staff ran across the fold onto the facing page");
        require(!staff.left || fold.offset(*staff.left) >= 0,
                "a staff's end was measured beyond the fold");
    }
}

void checkStavesLostAtCurl() {
    cv::Mat image(3000, 1988, CV_8U, cv::Scalar(245));
    for (int staff = 0; staff < 6; ++staff)
        for (int line = -2; line <= 2; ++line) {
            const int y = 520 + staff * 300 + line * 10;
            cv::line(image, {100, y}, {1800, y}, cv::Scalar(40), 1, cv::LINE_AA);
            cv::line(image, {1800, y}, {1900, y + 120}, cv::Scalar(40), 1, cv::LINE_AA);
        }
    const auto staves = dewarper::detectStaves(image);
    require(staves.size() == 6, "staves turning down at their ends were not found");
    for (const auto &staff : staves) {
        require(staff.left && std::abs(staff.left->x - 100) < 4, "a staff's true end was missed");
        require(!staff.right || staff.right->x > 1870,
                "a staff's end was measured where its lines only left their course");
    }
}

void checkFacingStavesSteppingAcross() {
    cv::Mat image(3000, 1988, CV_8U, cv::Scalar(245));
    const auto draw = [&](int centre, int from, int to) {
        for (int line = -2; line <= 2; ++line)
            cv::line(image, {from, centre + line * 10}, {to, centre + line * 10}, cv::Scalar(40), 1,
                     cv::LINE_AA);
    };
    for (int staff = 0; staff < 3; ++staff) {
        draw(520 + staff * 300, 100, 655);
        draw(580 + staff * 300, 660, 1850);
    }
    for (const int centre : {1450, 1750}) {
        draw(centre, 100, 675);
        draw(centre + 6, 720, 1850);
    }
    draw(2050, 100, 650);
    draw(2056, 695, 1850);
    const auto pages = dewarper::detectMusicPages(image, 1);
    require(pages.size() == 1 && pages.front().size() == 6,
            "staves stepping across the gutter changed the page's staves");
    for (const auto &staff : pages.front())
        require(staff.x.front() > 650, "staves that step at the gutter joined the facing page");
}

void checkBracketBesideStaves() {
    cv::Mat image(2000, 2000, CV_8U, cv::Scalar(245));
    for (int staff = 0; staff < 6; ++staff) {
        const int centre = 400 + staff * 220;
        for (int line = -2; line <= 2; ++line)
            cv::line(image, {300, centre + line * 10}, {1700, centre + line * 10}, cv::Scalar(40),
                     1);
        cv::rectangle(image, {292, centre - 30}, {296, centre + 30}, cv::Scalar(40), cv::FILLED);
    }
    for (const auto &staff : dewarper::detectStaves(image)) {
        require(staff.left.has_value(), "a staff beside a bracket has no left end");
        require(std::abs(staff.left->x - 300) <= 1.,
                "a staff's left end ran into the bracket beside it: " +
                    std::to_string(staff.left->x));
    }
}

void checkFaintShortStaff() {
    auto image = raster({960, 1024, 1088, 1152, 1216, 1280}, 8, {190, 190, 190, 190, 190});
    for (int y = 800; y < 875; ++y) {
        double ink = 0;
        for (int line = 0; line < 5; ++line) {
            double distance = (y - 820. - line * 8) / .8;
            ink += 50 * std::exp(-.5 * distance * distance);
        }
        for (int x = 100; x < 370; ++x)
            image.at<unsigned char>(y, x) = static_cast<unsigned char>(245 - ink);
    }
    auto staves = dewarper::detectStaves(image);
    require(staves.size() == 7, "a real short, faint staff was rejected as texture");
    require(staves.front().x.back() - staves.front().x.front() < 300,
            "short staff unexpectedly extended into background");
}

void checkTextBaselines() {
    cv::Mat image(3000, 1988, CV_8U, cv::Scalar(245));
    const std::array<std::string, 3> lines{
        "The poems in this book have a regular rhythm and a generous line spacing.",
        "A printed paragraph has letters and words separated by small blank gaps.",
        "Five neighboring text baselines must not be treated as a musical staff."};
    for (int row = 0; row < 40; ++row)
        cv::putText(image, lines[row % lines.size()], {300, 700 + row * 36},
                    cv::FONT_HERSHEY_SIMPLEX, .9, cv::Scalar(30), 2, cv::LINE_AA);
    bool rejected = false;
    try {
        dewarper::detectMusicPages(image);
    } catch (const dewarper::NoMusicDetected &) {
        rejected = true;
    }
    require(rejected, "regular text baselines were mistaken for continuous staff lines");
}

void checkRegularRulings() {
    cv::Mat halftone(2000, 1500, CV_8U, cv::Scalar(240));
    for (int y = 200; y < 1800; y += 60)
        cv::putText(halftone, "Printed prose beside a halftone photograph on the page.", {80, y},
                    cv::FONT_HERSHEY_SIMPLEX, .7, cv::Scalar(20), 2, cv::LINE_AA);
    const cv::Rect photograph(700, 500, 700, 900);
    halftone(photograph).setTo(200);
    for (int y = photograph.y; y < photograph.br().y; y += 6)
        for (int x = photograph.x; x < photograph.br().x; x += 6)
            cv::circle(halftone, {x, y}, 2, cv::Scalar(30), cv::FILLED);
    cv::Mat ruled(2000, 1500, CV_8U, cv::Scalar(240));
    for (int y = 100; y < 1900; y += 24)
        cv::line(ruled, {60, y}, {1440, y}, cv::Scalar(120), 1);
    for (const auto &[name, image] :
         {std::make_pair("a halftone screen", halftone), std::make_pair("ruled paper", ruled)}) {
        bool rejected = false;
        try {
            dewarper::detectMusicPages(image);
        } catch (const dewarper::NoMusicDetected &) {
            rejected = true;
        }
        require(rejected, std::string("the rows of ") + name + " were taken for staves");
    }
}

void checkResampling(const std::string &filename, int expected) {
    auto image = cv::imread(filename, cv::IMREAD_COLOR);
    require(!image.empty(), "cannot load resampling regression photograph");
    double scale = std::min(1., 3000. / std::max(image.cols, image.rows));
    for (int interpolation : {cv::INTER_AREA, cv::INTER_LANCZOS4}) {
        cv::Mat small, gray;
        cv::resize(image, small, {cvRound(image.cols * scale), cvRound(image.rows * scale)}, 0, 0,
                   interpolation);
        cv::cvtColor(small, gray, cv::COLOR_BGR2GRAY);
        std::vector<std::vector<dewarper::StaffTrace>> pages;
        try {
            pages = dewarper::detectMusicPages(gray);
        } catch (const dewarper::NoMusicDetected &) {
            require(expected == 0, "real photograph lost its music staves");
            continue;
        }
        require(expected != 0 && pages.size() == 1 && int(pages.front().size()) == expected,
                "incorrect real-photo staff count after interpolation " +
                    std::to_string(interpolation));
    }
}

cv::Mat spread() {
    cv::Mat ink = cv::Mat::zeros(1000, 1700, CV_64F);
    for (int page = 0; page < 2; ++page) {
        int left = page ? 900 : 100, right = page ? 1550 : 700;
        double middle = (left + right) / 2.;
        for (int staff = 0; staff < 12; ++staff) {
            for (int x = left + (staff == 0 ? 100 : 0); x <= right; ++x) {
                double bend = (page ? -1. : 1.) * .00008 * (x - middle) * (x - middle);
                for (int line = 0; line < 5; ++line) {
                    double center = 100 + staff * 65 + line * 6 + bend;
                    for (int y = std::max(0, int(center) - 4);
                         y <= std::min(ink.rows - 1, int(center) + 4); ++y) {
                        double distance = (y - center) / .8;
                        ink.at<double>(y, x) += 160 * std::exp(-.5 * distance * distance);
                    }
                }
            }
        }
    }
    cv::Mat image(ink.size(), CV_8U);
    for (int y = 0; y < ink.rows; ++y)
        for (int x = 0; x < ink.cols; ++x)
            image.at<unsigned char>(y, x) =
                static_cast<unsigned char>(std::clamp(245 - ink.at<double>(y, x), 0., 255.));
    return image;
}

void checkFacingPages() {
    auto image = spread();
    auto pages = dewarper::detectMusicPages(image);
    require(pages.size() == 2, "automatic mode missed a complete facing page");
    const auto negative = dewarper::detectMusicPages(255 - image);
    require(negative.size() == 2 && negative[0].size() == 12 && negative[1].size() == 12,
            "Light rulings on dark paper changed page or staff counts");
    for (size_t p = 0; p < pages.size(); ++p) {
        require(pages[p].size() == 12, "incorrect facing-page staff count");
        for (const auto &staff : pages[p]) {
            require(p ? staff.x.front() > 800 : staff.x.back() < 800,
                    "facing-page observations were mixed");
        }
    }
    require(dewarper::detectMusicPages(image, 1).size() == 1, "forced one returned two");
    require(dewarper::detectMusicPages(image, 2).size() == 2, "forced two failed");
    for (const auto &roi : {cv::Rect(0, 0, 1000, 1000), cv::Rect(650, 0, 1050, 1000)}) {
        auto one = dewarper::detectMusicPages(image(roi));
        require(one.size() == 1 && one.front().size() == 12,
                "a cropped neighboring strip became a second page");
    }
    bool failed = false;
    try {
        dewarper::detectMusicPages(image(cv::Rect(0, 0, 800, 1000)), 2);
    } catch (const dewarper::SecondMusicPageNotDetected &single) {
        failed = single.staves.size() == 12 && single.detected_count == 12;
        for (const auto &staff : single.staves)
            failed = failed && staff.x.back() < 800;
    }
    require(failed, "forced two accepted a single page, or lost the page it found");
}

void checkGutterRules() {
    for (int side : {-1, 1}) {
        cv::Mat page(480, 800, CV_8U, cv::Scalar(230));
        std::vector<dewarper::StaffTrace> staves;
        for (int y : {90, 180, 270, 360}) {
            auto &staff = staves.emplace_back();
            const int width = y == 360 ? 340 : 300;
            staff.left = cv::Point2d(400 - width, y);
            staff.right = cv::Point2d(400 + width, y);
            for (int x = 400 - width; x <= 400 + width; x += 10) {
                staff.x.push_back(x);
                staff.y.push_back({y - 20., y - 10., double(y), y + 10., y + 20.});
            }
            for (int dy : {-20, -10, 0, 10, 20})
                cv::line(page, {400 - width, y + dy}, {400 + width, y + dy}, 30, 2);
        }
        const int bar = 400 + side * 298, gutter = 400 + side * 320;
        for (int x : {bar, gutter})
            cv::line(page, {x, 70}, {x, 290}, 145, 2);
        const auto rules = dewarper::detectVerticalRules(page, staves);
        require(rules.size() == 2, "missing binding or faint barline");
        int bars = 0;
        for (const auto &rule : rules) {
            int observed = 0;
            const bool printed = rule.kind == "barline";
            bars += printed;
            for (const auto &p : rule.points)
                if (std::abs(p.y - 135.) < 15. || std::abs(p.y - 225.) < 15.) {
                    require(std::abs(p.x - (printed ? bar : gutter)) < .7,
                            "binding and faint barline were confused");
                    ++observed;
                }
            require(observed >= 8, "missing observations between staves");
        }
        require(bars == 1, "incorrect barline count near binding");
    }
}

void checkVerticalRules() {
    auto image = spread()(cv::Rect(0, 0, 800, 1000)).clone();
    auto addStroke = [&](int first_y, int last_y, auto position) {
        for (int y = first_y; y <= last_y; ++y) {
            double center = position(y);
            for (int x = int(center) - 4; x <= int(center) + 4; ++x) {
                double distance = (x - center) / .8;
                image.at<unsigned char>(y, x) = static_cast<unsigned char>(std::max(
                    0., image.at<unsigned char>(y, x) - 180 * std::exp(-.5 * distance * distance)));
            }
        }
    };
    addStroke(105, 835, [](int y) { return 350 + 8 * std::sin(y / 180.); });
    addStroke(105, 835, [](int y) { return 560 + 6 * std::cos(y / 150.); });
    addStroke(105, 835,
              [](int y) { return 350 + 8 * std::sin(y / 180.) - 8 - 2 * std::sin(y / 50.); });
    for (int y : {105, 835}) {
        double x = 350 + 8 * std::sin(y / 180.);
        cv::line(image, {int(x - 11), y}, {int(x), y}, cv::Scalar(20), 2);
    }
    for (int staff = 0; staff < 12; ++staff)
        addStroke(85 + staff * 65, 145 + staff * 65, [staff](int) { return 230. + staff * 8; });
    auto staves = dewarper::detectStaves(image);
    auto rules = dewarper::detectVerticalRules(image, staves);
    require(rules.size() == 2, "vertical rule detector accepted stems or missed a barline");
    for (const auto &rule : rules) {
        require(rule.points.size() >= 100, "vertical rule has insufficient real observations");
        bool first = rule.points.front().x < 450;
        for (auto point : rule.points) {
            double expected =
                first ? 350 + 8 * std::sin(point.y / 180.) : 560 + 6 * std::cos(point.y / 150.);
            require(std::abs(point.x - expected) < .7,
                    "vertical rule peak is not on its observed ink at y=" +
                        std::to_string(point.y) + ", error=" + std::to_string(point.x - expected));
        }
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        cv::setNumThreads(4);
        checkSpacing({960, 1024, 1088, 1152, 1216, 1280}, 8, {190, 135, 135, 135, 190});
        std::cout << "PASS: fundamental spacing despite stronger cross-staff aliases\n";
        checkSpacing({800, 1120, 1500}, 30, {190, 190, 190, 190, 190});
        std::cout << "PASS: genuine large staff spacing and first-system indentation\n";
        checkMixedSizesAndRaisedFacingLeaf();
        std::cout << "PASS: mixed staff sizes, indented system, and raised facing leaf\n";
        checkShortenedLowerSystems();
        std::cout << "PASS: shortened final systems retain both right-edge alignments\n";
        checkAlignedNotationGaps();
        std::cout << "PASS: aligned notation gaps do not split a continuous page\n";
        checkDetachedStaff();
        std::cout << "PASS: isolated music across a desk gap is excluded from the page\n";
        checkOverlappingLedgerAlias();
        std::cout << "PASS: ledger lines overlapping a longer staff are not extra staves\n";
        checkThickStaffCenters();
        std::cout << "PASS: thick bilevel rules are measured at their ink centers\n";
        checkRepeatedLedgerStack();
        std::cout << "PASS: repeated ledger-note stacks lack five independent continuous rows\n";
        checkClusteredFacingLeafBridges();
        std::cout << "PASS: clustered bridges do not extend onto a raised facing leaf\n";
        checkStaffBridgingNarrowGutter();
        std::cout << "PASS: a staff running across a narrow gutter stops at it\n";
        checkFacingStavesAtTheSameHeights();
        std::cout << "PASS: staves at the same heights stop at the gutter\n";
        checkFacingStavesSteppingAcross();
        std::cout << "PASS: staves that step at the gutter stop at it\n";
        checkStavesStopAtFold();
        std::cout << "PASS: staves and their ends stop at a fold\n";
        checkStavesLostAtCurl();
        std::cout << "PASS: lines leaving their course are no staff's end\n";
        checkBracketBesideStaves();
        std::cout << "PASS: a staff's end stops short of the bracket beside it\n";
        checkFaintShortStaff();
        std::cout << "PASS: genuine faint short staff survives texture filtering\n";
        checkTextBaselines();
        std::cout << "PASS: printed text baselines are not musical staves\n";
        checkRegularRulings();
        std::cout << "PASS: the rows of a halftone screen and of ruled paper are not staves\n";
        checkFacingPages();
        std::cout << "PASS: facing pages, cropped strips, and forced page counts\n";
        checkVerticalRules();
        checkGutterRules();
        std::cout
            << "PASS: curved vertical ink is measured; stems and adjacent brackets are excluded\n";
        if (argc == 3) {
            checkResampling(argv[1], std::stoi(argv[2]));
            std::cout << "PASS: supplied photograph retains expected staves after AREA/Lanczos\n";
        } else {
            require(argc == 1, "usage: staff-check [photograph expected_staff_count]");
        }
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
