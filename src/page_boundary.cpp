#include "page_boundary.hpp"
#include "dewarper/page_regions.hpp"
#include "gpu_analysis.hpp"
#include "pipeline_internal.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace dewarper {
namespace detail {
namespace {
const cv::Size kUnitSquare(2, 2);
int turns(const Document &document) { return (document.image.automatic_quarter_turns + 4) % 4; }

double middleColumn(const PageFold &fold, cv::Size size) {
    return foldColumn(fold, (size.height - 1) / 2.);
}

bool nearMiddle(const PageFold &fold, cv::Size size) {
    const double column = middleColumn(fold, size);
    return fold.vertical && column >= .32 * size.width && column <= .68 * size.width;
}

constexpr double kAtDivision = .02;
std::optional<std::size_t> nearestFacing(const std::vector<BoundingFold> &folds, std::size_t page,
                                         double column, cv::Size size) {
    std::optional<std::size_t> nearest;
    double least = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < folds.size(); ++i) {
        const auto &[fold, page_side, diagnostics] = folds[i];
        const double distance = std::abs(middleColumn(fold, size) - column);
        const double near = diagnostics.value("user", false) ? .05 : kAtDivision;
        if (page_side == facingSide(page) && distance <= near * size.width && distance < least) {
            nearest = i;
            least = distance;
        }
    }
    return nearest;
}

PageFold foundMeeting(const Document &document) {
    const auto size = analysisSize(document);
    auto division = spreadDivision(document);
    const std::array found{automaticPageFolds(document, 0), automaticPageFolds(document, 1)};
    for (std::size_t page = 0; page < 2; ++page)
        if (const auto dividing =
                nearestFacing(found[page], page, middleColumn(division, size), size))
            return found[page][*dividing].fold;
    for (const auto &left : found[0])
        for (const auto &right : found[1])
            if (left.page_side == facingSide(0) && right.page_side == facingSide(1) &&
                left.fold.points == right.fold.points)
                return left.fold;
    return division;
}

std::pair<double, double> columnsSpanned(const PageFold &line, int rows) {
    auto [least, most] = std::minmax({foldColumn(line, 0.), foldColumn(line, rows - 1.)});
    for (const auto &point : line.points)
        if (point.y >= 0. && point.y < rows) {
            least = std::min(least, point.x);
            most = std::max(most, point.x);
        }
    return {least, most};
}

std::vector<cv::Point2d> ownPoints(const Document &document, std::size_t page) {
    const auto &fit = document.pages.at(page);
    auto points = mixedTextEnds(fit.model);
    for (const auto &point :
         targetInkOutline(fit, *foundPageFolds(document), .01 * analysisSize(document).width))
        points.emplace_back(point);
    for (const auto &staff : fit.staves) {
        for (std::size_t i = 0; i < std::min(staff.x.size(), staff.y.size()); ++i)
            for (const double y : staff.y[i])
                points.emplace_back(staff.x[i], y);
        for (const auto &end : {staff.left, staff.right})
            if (end)
                points.push_back(*end);
    }
    if (fit.evidence)
        for (const auto &row : fit.evidence->text_baselines)
            points.insert(points.end(), row.begin(), row.end());
    std::vector<cv::Point2d> edited;
    for (const auto &control : fit.controls)
        if (control.edited)
            edited.push_back(control.position);
    const auto placed = preparedProjection(document, page)->forward(edited);
    points.insert(points.end(), placed.begin(), placed.end());
    points.erase(std::remove_if(points.begin(), points.end(),
                                [](cv::Point2d point) { return !finite(point); }),
                 points.end());
    return points;
}

bool printBetween(const cv::Mat &gray, const PageFold &from, const PageFold &to, cv::Range rows) {
    const int stroke = std::max(7, static_cast<int>(std::min(gray.cols, gray.rows) * .01)) | 1;
    const auto [from_least, from_most] = columnsSpanned(from, gray.rows);
    const auto [to_least, to_most] = columnsSpanned(to, gray.rows);
    const double limit = gray.cols, near = .005 * gray.cols;
    const int left = static_cast<int>(std::clamp(std::min(from_least, to_least) - near, 0., limit)),
              right = static_cast<int>(
                  std::clamp(std::ceil(std::max(from_most, to_most) + near) + 1., 0., limit));
    const cv::Rect area(left, rows.start, right - left, rows.size());
    if (area.width <= 0 || area.height <= 0)
        return false;
    const cv::Rect around = cv::Rect(area.x - stroke, area.y - stroke, area.width + 2 * stroke,
                                     area.height + 2 * stroke) &
                            cv::Rect({}, gray.size());
    cv::Mat paper;
    const cv::Mat cropped = gray(around).clone();
    detail::morphologyEx(cropped, paper, cv::MORPH_CLOSE,
                         cv::getStructuringElement(cv::MORPH_RECT, {stroke, stroke}));
    cv::Mat marks = gray(area) < .6 * paper(area - around.tl());
    for (int y = 0; y < marks.rows; ++y) {
        const double before = foldColumn(from, area.y + y), after = foldColumn(to, area.y + y);
        const double along = std::abs(after - before) < 1. ? 0. : after < before ? near : -near;
        const auto [first, last] = std::minmax({before + along, after});
        const int begin = static_cast<int>(std::clamp(first - left, 0., double(marks.cols))),
                  end = static_cast<int>(std::clamp(last - left, 0., double(marks.cols)));
        marks.row(y).colRange(0, begin).setTo(0);
        marks.row(y).colRange(end, marks.cols).setTo(0);
    }
    cv::Mat labels, stats, centroids;
    const int count = detail::connectedComponentsWithStats(marks, labels, stats, centroids);
    const double speck = .002 * std::max(gray.cols, gray.rows);
    for (int i = 1; i < count; ++i) {
        const int width = stats.at<int>(i, cv::CC_STAT_WIDTH),
                  height = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        if (stats.at<int>(i, cv::CC_STAT_AREA) >= speck * speck && height < 4 * width)
            return true;
    }
    return false;
}
} // namespace

PageFold uprightLine(double column, cv::Size size) {
    PageFold line;
    line.points = {{column, 0.}, {column, size.height - 1.}};
    return line;
}

PageFold transposed(PageFold fold) {
    for (auto &point : fold.points)
        std::swap(point.x, point.y);
    fold.vertical = !fold.vertical;
    return fold;
}

PageFold boundaryLine(const Document &document, const PageBoundary &boundary) {
    const auto size = analysisSize(document);
    PageFold line;
    for (const auto &point : boundary.points) {
        const auto turned = rotatedPixel(point.x, point.y, turns(document), kUnitSquare);
        line.points.emplace_back(turned.x * (size.width - 1), turned.y * (size.height - 1));
    }
    line.editable_points = boundary.editable_points;
    line.support = 1.;
    line.diagnostics = {{"user", true}};
    const auto run = line.points.back() - line.points.front();
    line.vertical = std::abs(run.y) >= std::abs(run.x);
    if ((line.vertical ? run.y : run.x) < 0) {
        std::reverse(line.points.begin(), line.points.end());
        std::reverse(line.editable_points.begin(), line.editable_points.end());
        for (auto &handle : line.editable_points)
            handle = line.points.size() - 1 - handle;
    }
    return line;
}

PageBoundary boundaryAt(const Document &document, const PageFold &line) {
    const auto size = analysisSize(document);
    PageBoundary boundary;
    for (const auto &point : line.points)
        boundary.points.push_back(unrotatedPixel(point.x / std::max(1, size.width - 1),
                                                 point.y / std::max(1, size.height - 1),
                                                 turns(document), kUnitSquare));
    boundary.editable_points = line.editable_points;
    return boundary;
}

std::optional<BoundingFold> userBoundary(const Document &document, std::size_t page) {
    if (!document.options.boundary || document.options.boundary->points.empty())
        return std::nullopt;
    return BoundingFold{boundaryLine(document, *document.options.boundary),
                        facingSide(page),
                        {{"user", true}, {"bounds_page", true}}};
}

bool pagesStacked(const Document &document) {
    const auto boundary = userBoundary(document, 0);
    return boundary && !boundary->fold.vertical;
}

PageFold likelyBoundary(const Document &document) {
    const auto size = analysisSize(document);
    if (document.pages.size() == 1 && document.pages[0].folds)
        for (const auto &bound : *document.pages[0].folds)
            if (nearMiddle(bound.fold, size))
                return bound.fold;
    const auto found = foundPageFolds(document);
    for (const auto &fold : *found)
        if (nearMiddle(fold, size))
            return fold;
    const auto regions = splitAtFold(grayPixels(document));
    return uprightLine(regions.empty() ? (size.width - 1) / 2. : regions[1].x, size);
}

std::optional<std::size_t> dividingFold(const Document &document, std::size_t page,
                                        const std::vector<BoundingFold> &folds) {
    if (document.pages.size() != 2 || document.options.boundary || folds.empty())
        return std::nullopt;
    const auto size = analysisSize(document);
    return nearestFacing(folds, page, middleColumn(foundMeeting(document), size), size);
}

PageFold meetingLine(const Document &document, std::size_t page) {
    if (const auto boundary = userBoundary(document, page))
        return boundary->fold;
    for (const auto side : {page, 1 - page}) {
        auto folds = pageFolds(document, side);
        if (const auto dividing = dividingFold(document, side, folds))
            return std::move(folds[*dividing].fold);
    }
    return foundMeeting(document);
}

cv::Rect regionBeside(const BoundingFold &boundary, cv::Size size) {
    if (!boundary.fold.vertical) {
        const auto region = regionBeside({transposed(boundary.fold), boundary.page_side, {}},
                                         {size.height, size.width});
        return {region.y, region.x, region.height, region.width};
    }
    const auto [least, most] = columnsSpanned(boundary.fold, size.height);
    const auto column = [&](double at) {
        return static_cast<int>(std::clamp(at, 1., std::max(1., size.width - 1.)));
    };
    const int left = boundary.page_side < 0 ? 0 : column(std::floor(least)),
              right = boundary.page_side < 0 ? column(std::ceil(most)) : size.width;
    return {left, 0, right - left, size.height};
}

cv::Mat withoutFacingPage(const cv::Mat &gray, const BoundingFold &boundary) {
    if (!boundary.fold.vertical)
        return withoutFacingPage(gray.t(), {transposed(boundary.fold), boundary.page_side, {}}).t();
    const bool left = boundary.page_side < 0;
    const int strip = std::max(4, gray.cols / 100);
    std::vector<int> columns(static_cast<std::size_t>(gray.rows));
    cv::Mat tones(gray.rows, 1, CV_8U, cv::Scalar(255));
    std::vector<std::uint8_t> beside;
    for (int y = 0; y < gray.rows; ++y) {
        const int at = columns[y] = static_cast<int>(
            std::clamp(std::round(foldColumn(boundary.fold, y)), 0., double(gray.cols)));
        const int from = left ? std::max(0, at - strip) : at,
                  to = left ? at : std::min(gray.cols, at + strip);
        const auto *row = gray.ptr<std::uint8_t>(y);
        beside.assign(row + from, row + to);
        if (!beside.empty()) {
            const auto middle = beside.begin() + beside.size() / 2;
            std::nth_element(beside.begin(), middle, beside.end());
            tones.at<std::uint8_t>(y) = *middle;
        } else if (y)
            tones.at<std::uint8_t>(y) = tones.at<std::uint8_t>(y - 1);
    }
    cv::blur(tones, tones, {1, std::max(3, gray.rows / 50) | 1});
    auto page = gray.clone();
    for (int y = 0; y < gray.rows; ++y)
        page.row(y)
            .colRange(left ? columns[y] : 0, left ? gray.cols : columns[y])
            .setTo(tones.at<std::uint8_t>(y));
    return page;
}

nlohmann::json boundaryJson(const PageBoundary &boundary) {
    return {{"points", detail::points(boundary.points)},
            {"editable_points", boundary.editable_points}};
}

PageBoundary boundaryFromJson(const nlohmann::json &saved) {
    PageBoundary boundary;
    for (const auto &point : saved.at("points"))
        boundary.points.emplace_back(point.at(0).get<double>(), point.at(1).get<double>());
    boundary.editable_points = saved.value("editable_points", std::vector<std::size_t>{});
    const auto &points = boundary.points;
    const auto &handles = boundary.editable_points;
    constexpr double farthest = 10.;
    if (points.size() == 1 || points.size() > kMaximumFoldPoints ||
        (!points.empty() && cv::norm(points.back() - points.front()) < 1e-6) ||
        !std::all_of(points.begin(), points.end(),
                     [](cv::Point2d point) {
                         return std::abs(point.x) <= farthest && std::abs(point.y) <= farthest;
                     }) ||
        std::any_of(handles.begin(), handles.end(),
                    [&](std::size_t handle) { return !handle || handle + 1 >= points.size(); }))
        throw Error("invalid saved page boundary");
    return boundary;
}
} // namespace detail

bool boundaryMovesFreely(const Document &document, const PageBoundary &boundary) {
    using namespace detail;
    if (document.pages.size() != 2 || boundary.points.empty())
        return false;
    const auto to = boundaryLine(document, boundary);
    const auto size = analysisSize(document);
    const int length = to.vertical ? size.height : size.width;
    int first = length, last = 0;
    std::vector<PageFold> lines;
    for (std::size_t page = 0; page < 2; ++page) {
        const auto from = meetingLine(document, page);
        if (from.vertical != to.vertical)
            return false;
        auto points = ownPoints(document, page);
        for (const auto &point : points) {
            const double before = from.offset(point), after = to.offset(point);
            if (before != after && before * after <= 0.)
                return false;
        }
        if (points.empty())
            for (const auto &point : printOutline(document.pages[page]))
                points.emplace_back(point);
        for (const auto &point : points) {
            const int at =
                static_cast<int>(std::clamp(to.vertical ? point.y : point.x, 0., double(length)));
            first = std::min(first, at);
            last = std::max(last, at);
        }
        lines.push_back(from);
    }
    if (first >= last)
        return false;
    if (!document.options.boundary) {
        auto division = spreadDivision(document);
        if (std::abs(middleColumn(lines[0], size) - middleColumn(division, size)) >
            kAtDivision * size.width)
            lines.push_back(std::move(division));
    }
    const auto gray = grayPixels(document);
    return std::none_of(lines.begin(), lines.end(), [&](const PageFold &from) {
        return to.vertical
                   ? printBetween(gray, from, to, {first, last})
                   : printBetween(gray.t(), transposed(from), transposed(to), {first, last});
    });
}
} // namespace dewarper
