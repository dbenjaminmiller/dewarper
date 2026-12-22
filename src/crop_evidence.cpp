#include "crop_evidence.hpp"
#include "crop_models.hpp"
#include "gpu_analysis.hpp"
#include "parallel.hpp"
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <mutex>
#include <optional>
#include <utility>

namespace dewarper::detail {
namespace {
const cv::Scalar kFillGrey(48, 48, 48);
constexpr double kModelContext = .10;

double secondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

cv::Rect contextRegion(const cv::Rect &box, cv::Size within) {
    const int pad = cvRound(kModelContext * std::max(box.width, box.height));
    const cv::Rect whole(cv::Point(), within);
    const auto region =
        cv::Rect(box.x - pad, box.y - pad, box.width + 2 * pad, box.height + 2 * pad) & whole;
    return region.area() > 0 ? region : whole;
}

cv::Rect modelRegion(const EvidenceView &view) {
    return contextRegion(view.engines_box, view.bgr.size());
}

cv::Rect pageRegion(const EvidenceView &view, const std::vector<Evidence> &earlier) {
    cv::Rect box = view.engines_box;
    for (const auto &evidence : earlier)
        if (evidence.source == "docaligner" && evidence.available)
            if (const auto *page = evidence.region("page"); page && !page->shapes.empty())
                box |= cv::boundingRect(page->shapes.front());
    return contextRegion(box, view.bgr.size());
}

cv::Mat holesFilled(const cv::Mat &mask) {
    cv::Mat framed;
    cv::copyMakeBorder(mask, framed, 1, 1, 1, 1, cv::BORDER_CONSTANT, cv::Scalar(0));
    cv::floodFill(framed, cv::Point(0, 0), cv::Scalar(128));
    return framed(cv::Rect(1, 1, mask.cols, mask.rows)) != 128;
}

cv::Mat pageComponent(const cv::Mat &mask, int *parts) {
    const int k = std::max(1, cvRound(.006 * std::max(mask.cols, mask.rows)));
    cv::Mat opened;
    detail::morphologyEx(mask, opened, cv::MORPH_OPEN,
                         cv::getStructuringElement(cv::MORPH_RECT, {2 * k + 1, 2 * k + 1}));
    cv::Mat labels, stats, centroids;
    const int count = cv::connectedComponentsWithStats(opened, labels, stats, centroids, 4);
    int largest = 0, largest_area = 0;
    for (int i = 1; i < count; ++i)
        if (stats.at<int>(i, cv::CC_STAT_AREA) > largest_area) {
            largest_area = stats.at<int>(i, cv::CC_STAT_AREA);
            largest = i;
        }
    if (parts) {
        *parts = 0;
        for (int i = 1; i < count; ++i)
            if (stats.at<int>(i, cv::CC_STAT_AREA) >= largest_area / 20)
                ++*parts;
    }
    if (largest == 0)
        return cv::Mat::zeros(mask.size(), CV_8U);
    return holesFilled(labels == largest);
}

nlohmann::json pointJson(cv::Point2d point) { return nlohmann::json::array({point.x, point.y}); }

nlohmann::json outlineJson(const cv::Mat &mask, const FlatGrid &grid) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    nlohmann::json points = nlohmann::json::array();
    if (contours.empty())
        return points;
    const auto largest =
        std::max_element(contours.begin(), contours.end(), [](const auto &a, const auto &b) {
            return cv::contourArea(a) < cv::contourArea(b);
        });
    std::vector<cv::Point> simplified;
    cv::approxPolyDP(*largest, simplified, 1., true);
    for (const auto &point : simplified)
        points.push_back(pointJson(grid.flat(cv::Point2d(point.x + .5, point.y + .5))));
    return points;
}

cv::Mat surfaceLikeness(const cv::Mat &embedding, const cv::Mat &page, cv::Size size) {
    if (embedding.dims != 4 || embedding.size[1] < 1)
        return {};
    const int channels = embedding.size[1], rows = embedding.size[2], cols = embedding.size[3];
    cv::Mat inside;
    const int k = std::max(1, cvRound(.1 * std::min(page.cols, page.rows)));
    detail::erode(page, inside, cv::getStructuringElement(cv::MORPH_RECT, {2 * k + 1, 2 * k + 1}));
    cv::Mat cells;
    cv::resize(inside, cells, cv::Size(cols, rows), 0, 0, cv::INTER_AREA);
    const int n = rows * cols;
    cv::Mat features(n, channels, CV_32F);
    for (int c = 0; c < channels; ++c) {
        const float *plane = embedding.ptr<float>(0, c);
        for (int i = 0; i < n; ++i)
            features.ptr<float>(i)[c] = plane[i];
    }
    std::vector<float> mean(channels, 0.f);
    int count = 0;
    const auto *cell_ptr = cells.ptr<std::uint8_t>();
    for (int i = 0; i < n; ++i) {
        float *row = features.ptr<float>(i);
        double sq = 0.;
        for (int c = 0; c < channels; ++c)
            sq += double(row[c]) * row[c];
        if (sq > 0.) {
            const float inv = static_cast<float>(1. / std::sqrt(sq));
            for (int c = 0; c < channels; ++c)
                row[c] *= inv;
        }
        if (cell_ptr[i] > 200) {
            for (int c = 0; c < channels; ++c)
                mean[c] += row[c];
            ++count;
        }
    }
    if (count < 4)
        return {};
    double mean_sq = 0.;
    for (int c = 0; c < channels; ++c)
        mean_sq += double(mean[c]) * mean[c];
    if (mean_sq > 0.) {
        const float inv = static_cast<float>(1. / std::sqrt(mean_sq));
        for (int c = 0; c < channels; ++c)
            mean[c] *= inv;
    }
    cv::Mat mean_mat(channels, 1, CV_32F, mean.data());
    cv::Mat likeness_flat;
    cv::gemm(features, mean_mat, 1., cv::noArray(), 0., likeness_flat);
    cv::Mat likeness = likeness_flat.reshape(1, rows);
    cv::Mat up;
    cv::resize(likeness, up, size, 0, 0, cv::INTER_LINEAR);
    cv::Mat bytes;
    up.convertTo(bytes, CV_8U, 255.);
    return bytes;
}

constexpr double kSamGuardCover = .5;

class DocAlignerSource : public EvidenceSource {
  public:
    std::string name() const override { return "docaligner"; }
    Evidence gather(const EvidenceRequest &request) const override {
        Evidence evidence;
        evidence.source = name();
        const auto availability = models::docAlignerAvailability();
        if (!availability.available) {
            evidence.unavailable = availability.because;
            return evidence;
        }
        const auto &view = request.view;
        struct Attempt {
            cv::Rect region;
            std::optional<models::PageCorners> corners;
            std::vector<cv::Point2d> quad;
            double seconds = 0.;
        };
        const auto attempt = [&](const cv::Rect &region) {
            Attempt result;
            result.region = region;
            const int pad = cvRound(.12 * std::max(region.width, region.height));
            cv::Mat framed;
            cv::copyMakeBorder(view.bgr(region), framed, pad, pad, pad, pad, cv::BORDER_CONSTANT,
                               kFillGrey);
            result.corners = models::pageCorners(framed);
            if (result.corners) {
                result.seconds = result.corners->seconds;
                for (const auto &corner : result.corners->corners)
                    if (corner)
                        result.quad.push_back(*corner +
                                              cv::Point2d(region.x - pad, region.y - pad));
            }
            return result;
        };
        auto chosen = attempt(modelRegion(view));
        bool whole = false;
        const auto inside = [](const Attempt &a, const cv::Rect &region) {
            const double margin = .02 * std::max(region.width, region.height);
            return std::all_of(a.quad.begin(), a.quad.end(), [&](const cv::Point2d &point) {
                return point.x >= region.x - margin && point.y >= region.y - margin &&
                       point.x <= region.br().x + margin && point.y <= region.br().y + margin;
            });
        };
        double seconds = chosen.seconds;
        if (!chosen.corners || !chosen.corners->complete() || !inside(chosen, chosen.region)) {
            auto wider = attempt(cv::Rect(cv::Point(), view.bgr.size()));
            seconds += wider.seconds;
            const cv::Point2d centre(view.engines_box.x + view.engines_box.width / 2.,
                                     view.engines_box.y + view.engines_box.height / 2.);
            std::vector<cv::Point2f> polygon(wider.quad.begin(), wider.quad.end());
            if (wider.corners && wider.corners->complete() &&
                cv::pointPolygonTest(polygon, cv::Point2f(centre), false) > 0) {
                chosen = std::move(wider);
                whole = true;
            }
        }
        if (!chosen.corners) {
            evidence.unavailable = "DocAligner did not run";
            return evidence;
        }
        const auto &corners = *chosen.corners;
        evidence.available = true;
        evidence.seconds = seconds;
        nlohmann::json points = nlohmann::json::array();
        for (std::size_t k = 0, q = 0; k < corners.corners.size(); ++k)
            points.push_back(corners.corners[k] ? pointJson(view.grid.flat(chosen.quad[q++]))
                                                : nlohmann::json(nullptr));
        const double least_peak = *std::min_element(corners.peaks.begin(), corners.peaks.end());
        const auto &region = chosen.region;
        evidence.report = {{"corners_flat", points},
                           {"peaks", corners.peaks},
                           {"areas", corners.areas},
                           {"blobs", corners.blobs},
                           {"complete", corners.complete()},
                           {"least_peak", least_peak},
                           {"whole_view", whole},
                           {"region_view", {region.x, region.y, region.width, region.height}},
                           {"seconds", seconds}};
        if (!corners.complete()) {
            evidence.unavailable = "no quadrilateral: a corner is missing";
            return evidence;
        }
        cv::Mat mask = cv::Mat::zeros(view.bgr.size(), CV_8U);
        std::vector<cv::Point> polygon;
        for (const auto &point : chosen.quad)
            polygon.emplace_back(cvRound(point.x * 16), cvRound(point.y * 16));
        cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{polygon}, 255, cv::LINE_8, 4);
        RegionEvidence page;
        page.kind = "page";
        page.mask = mask;
        page.shapes.push_back({});
        for (const auto &point : chosen.quad)
            page.shapes.back().emplace_back(point);
        page.confidence = least_peak;
        page.reason = "DocAligner's quadrilateral";
        evidence.regions.push_back(page);
        for (const auto side : kCropSides)
            evidence.sides.push_back({side, sideProfile(mask, side), least_peak,
                                      "a side of DocAligner's quadrilateral"});
        return evidence;
    }
};

class SamSource : public EvidenceSource {
  public:
    explicit SamSource(bool surface) : surface_(surface) {}
    std::string name() const override { return "sam2"; }
    std::vector<std::string> reads() const override { return {"docaligner"}; }
    Evidence gather(const EvidenceRequest &request) const override {
        Evidence evidence;
        evidence.source = name();
        const auto availability = models::samAvailability();
        if (!availability.available) {
            evidence.unavailable = availability.because;
            return evidence;
        }
        const auto &view = request.view;
        const cv::Rect region = pageRegion(view, request.earlier);
        const cv::Mat input = view.bgr(region).clone();
        const auto image = models::samEncode(input);
        if (!image) {
            evidence.unavailable = "SAM 2's encoder did not run";
            return evidence;
        }
        models::SamPrompt prompt;
        std::string prompted = "the engines' page";
        cv::Rect2d box = cv::Rect2d(view.engines_box) - cv::Point2d(region.tl());
        std::vector<cv::Point2f> quad;
        for (const auto &earlier : request.earlier)
            if (earlier.source == "docaligner" && earlier.available)
                if (const auto *page = earlier.region("page"); page && !page->shapes.empty()) {
                    std::vector<cv::Point2f> shifted;
                    for (const auto &point : page->shapes.front())
                        shifted.push_back(point - cv::Point2f(region.tl()));
                    float x0 = shifted[0].x, y0 = shifted[0].y, x1 = x0, y1 = y0;
                    for (const auto &point : shifted) {
                        x0 = std::min(x0, point.x);
                        y0 = std::min(y0, point.y);
                        x1 = std::max(x1, point.x);
                        y1 = std::max(y1, point.y);
                    }
                    box = cv::Rect2d(x0, y0, x1 - x0, y1 - y0);
                    quad = shifted;
                    prompted = "DocAligner's quadrilateral";
                }
        const double x0 = std::max(0., box.x), y0 = std::max(0., box.y);
        const double x1 = std::min(double(input.cols - 1), box.br().x),
                     y1 = std::min(double(input.rows - 1), box.br().y);
        prompt.box = cv::Rect2f(float(x0), float(y0), float(x1 - x0), float(y1 - y0));
        const auto masks = models::samDecode(*image, prompt);
        if (!masks || masks->scores.empty()) {
            evidence.unavailable = "SAM 2's decoder did not run";
            return evidence;
        }
        if (quad.empty())
            quad = {cv::Point2f(float(x0), float(y0)), cv::Point2f(float(x1), float(y0)),
                    cv::Point2f(float(x1), float(y1)), cv::Point2f(float(x0), float(y1))};
        cv::Mat prompt_area = cv::Mat::zeros(input.size(), CV_8U);
        {
            std::vector<cv::Point> points;
            for (const auto &point : quad)
                points.emplace_back(cvRound(point.x), cvRound(point.y));
            cv::fillPoly(prompt_area, std::vector<std::vector<cv::Point>>{points}, 255);
        }
        const double quad_area = std::max(1, cv::countNonZero(prompt_area));
        std::vector<double> covers, matches;
        std::vector<cv::Mat> candidate_masks;
        candidate_masks.reserve(masks->logits.size());
        for (const auto &logits : masks->logits) {
            cv::Mat candidate = models::samMask(logits, input.size());
            const double both = cv::countNonZero(candidate & prompt_area),
                         either = cv::countNonZero(candidate | prompt_area);
            covers.push_back(both / quad_area);
            matches.push_back(either > 0. ? both / either : 0.);
            candidate_masks.push_back(std::move(candidate));
        }
        auto best = static_cast<std::size_t>(
            std::max_element(masks->scores.begin(), masks->scores.end()) - masks->scores.begin());
        const bool guarded = best < covers.size() && covers[best] < kSamGuardCover;
        if (guarded)
            best = static_cast<std::size_t>(std::max_element(matches.begin(), matches.end()) -
                                            matches.begin());
        int parts = 0;
        const cv::Mat page_part = pageComponent(candidate_masks[best], &parts);
        cv::Mat mask = cv::Mat::zeros(view.bgr.size(), CV_8U);
        page_part.copyTo(mask(region));
        nlohmann::json touches = nlohmann::json::object();
        std::array<bool, 4> touched{};
        for (const auto side : kCropSides) {
            const bool horizontal = horizontalSide(side);
            const int line = side == CropSide::Left    ? region.x
                             : side == CropSide::Top   ? region.y
                             : side == CropSide::Right ? region.br().x - 1
                                                       : region.br().y - 1;
            const int beyond = lowSide(side) ? line - 1 : line + 1;
            const int length = horizontal ? region.width : region.height;
            int on_border = 0, going_on = 0;
            for (int i = 0; i < length; ++i) {
                const int x = horizontal ? region.x + i : line,
                          y = horizontal ? line : region.y + i;
                if (!mask.at<std::uint8_t>(y, x))
                    continue;
                ++on_border;
                const int bx = horizontal ? x : beyond, by = horizontal ? beyond : y;
                if (bx >= 0 && by >= 0 && bx < view.photo.cols && by < view.photo.rows &&
                    view.photo.at<std::uint8_t>(by, bx))
                    ++going_on;
            }
            touched[static_cast<std::size_t>(side)] = going_on > .1 * length;
            touches[sideName(side)] = {{"on_border", on_border}, {"photograph_beyond", going_on}};
        }
        evidence.available = true;
        evidence.seconds = image->seconds + masks->seconds;
        evidence.report = {{"prompt", prompted},
                           {"prompt_box_flat",
                            {pointJson(view.grid.flat(cv::Point2d(region.x + x0, region.y + y0))),
                             pointJson(view.grid.flat(cv::Point2d(region.x + x1, region.y + y1)))}},
                           {"scores", masks->scores},
                           {"picked", best},
                           {"quad_cover", covers},
                           {"quad_iou", matches},
                           {"guarded", guarded},
                           {"parts", parts},
                           {"area_share", cv::countNonZero(page_part) / double(region.area())},
                           {"page_flat", outlineJson(mask, view.grid)},
                           {"touches", touches},
                           {"region_view", {region.x, region.y, region.width, region.height}},
                           {"encode_seconds", image->seconds},
                           {"decode_seconds", masks->seconds}};
        RegionEvidence page;
        page.kind = "page";
        page.mask = mask;
        page.confidence = masks->scores[best];
        page.reason = "SAM 2's mask, prompted by " + prompted;
        evidence.regions.push_back(page);
        if (const cv::Mat likeness =
                surface_ ? surfaceLikeness(image->features[0], page_part, input.size()) : cv::Mat();
            !likeness.empty()) {
            RegionEvidence surface;
            surface.kind = "surface";
            surface.mask = cv::Mat::zeros(view.bgr.size(), CV_8U);
            likeness.copyTo(surface.mask(region));
            surface.confidence = masks->scores[best];
            surface.reason = "SAM 2's features alike the page's own";
            evidence.regions.push_back(surface);
        }
        for (const auto side : kCropSides) {
            const bool unsure = touched[static_cast<std::size_t>(side)];
            evidence.sides.push_back({side, sideProfile(mask, side), unsure ? 0. : 1.,
                                      unsure ? "SAM 2's page reaches its region's border, the "
                                               "photograph going on"
                                             : "SAM 2's page"});
        }
        return evidence;
    }

  private:
    bool surface_;
};

class TextSource : public EvidenceSource {
  public:
    std::string name() const override { return "ppocrv5"; }
    std::vector<std::string> reads() const override { return {"docaligner"}; }
    Evidence gather(const EvidenceRequest &request) const override {
        Evidence evidence;
        evidence.source = name();
        const auto availability = models::textAvailability();
        if (!availability.available) {
            evidence.unavailable = availability.because;
            return evidence;
        }
        const auto &view = request.view;
        const cv::Rect region = pageRegion(view, request.earlier);
        const int long_side =
            std::clamp(std::max(region.width, region.height), 1536, 2560) / 32 * 32;
        const auto lines = models::textLines(view.bgr(region), long_side);
        if (!lines) {
            evidence.unavailable = "the text detection did not run";
            return evidence;
        }
        evidence.available = true;
        evidence.seconds = lines->seconds;
        RegionEvidence text;
        text.kind = "text";
        for (const auto &line : lines->lines) {
            std::vector<cv::Point2f> shape;
            for (const auto &point : line.polygon)
                shape.push_back(point + cv::Point2f(region.tl()));
            text.shapes.push_back(shape);
            text.scores.push_back(line.score);
        }
        text.confidence = 1.;
        text.reason = "PP-OCRv5's lines of text";
        evidence.regions.push_back(text);
        if (!lines->probability.empty()) {
            RegionEvidence ink;
            ink.kind = "text_ink";
            ink.mask = cv::Mat::zeros(view.bgr.size(), CV_8U);
            cv::Mat resized, bytes;
            cv::resize(lines->probability, resized, region.size(), 0, 0, cv::INTER_LINEAR);
            resized.convertTo(bytes, CV_8U, 255.);
            bytes.copyTo(ink.mask(region));
            ink.confidence = 1.;
            ink.reason = "PP-OCRv5's text probability";
            evidence.regions.push_back(ink);
        }
        evidence.report = {{"lines", lines->lines.size()},
                           {"input", {lines->input.width, lines->input.height}},
                           {"region_view", {region.x, region.y, region.width, region.height}},
                           {"seconds", lines->seconds}};
        return evidence;
    }
};
} // namespace

const char *sideName(CropSide side) {
    switch (side) {
    case CropSide::Left:
        return "left";
    case CropSide::Top:
        return "top";
    case CropSide::Right:
        return "right";
    case CropSide::Bottom:
        return "bottom";
    }
    return "";
}

const RegionEvidence *Evidence::region(const std::string &kind) const {
    for (const auto &candidate : regions)
        if (candidate.kind == kind)
            return &candidate;
    return nullptr;
}
const SideEvidence *Evidence::side(CropSide wanted) const {
    for (const auto &candidate : sides)
        if (candidate.side == wanted)
            return &candidate;
    return nullptr;
}

EvidenceView renderEvidenceView(const Document &document, const PageProjection &projection,
                                const CanvasGeometry &geometry, const cv::Rect2d &region,
                                const cv::Rect2d &engines_box, const PipelineCallbacks &callbacks,
                                double scale) {
    checkCancelled(callbacks);
    Options options;
    options.scale = scale;
    const Canvas whole = canvasForGeometry(geometry, options);
    const double ppu = whole.ppu;
    const auto pixel = [&](cv::Point2d point) { return (point - whole.origin) * ppu; };
    const auto low = pixel(region.tl()), high = pixel(region.br());
    const int x0 = std::clamp(int(std::floor(low.x)), 0, whole.size.width - 1);
    const int y0 = std::clamp(int(std::floor(low.y)), 0, whole.size.height - 1);
    const int x1 = std::clamp(int(std::ceil(high.x)), x0 + 1, whole.size.width);
    const int y1 = std::clamp(int(std::ceil(high.y)), y0 + 1, whole.size.height);
    EvidenceView view;
    view.grid.origin = whole.origin + cv::Point2d(x0, y0) * (1. / ppu);
    view.grid.ppu = ppu;
    view.grid.size = {x1 - x0, y1 - y0};
    Canvas canvas;
    canvas.origin = view.grid.origin;
    canvas.ppu = canvas.yppu = ppu;
    canvas.size = view.grid.size;
    const cv::Mat analysis = analysisPixels(document);
    const cv::Mat everywhere(analysis.size(), CV_8U, cv::Scalar(255));
    const cv::Mat rendered =
        warpedRows(analysis, projection, 1., canvas, 0, canvas.size.height, everywhere);
    cv::Mat alpha;
    cv::extractChannel(rendered, alpha, 3);
    view.photo = alpha >= 128;
    alpha.release();
    cv::cvtColor(rendered, view.bgr, cv::COLOR_BGRA2BGR);
    view.bgr.setTo(kFillGrey, ~view.photo);
    const auto box_low = view.grid.pixel(engines_box.tl()),
               box_high = view.grid.pixel(engines_box.br());
    view.engines_box = cv::Rect(cv::Point(int(std::floor(box_low.x)), int(std::floor(box_low.y))),
                                cv::Point(int(std::ceil(box_high.x)), int(std::ceil(box_high.y)))) &
                       cv::Rect(cv::Point(), view.grid.size);
    cv::Mat gray;
    cv::cvtColor(view.bgr, gray, cv::COLOR_BGR2GRAY);
    const int diameter =
        std::max(5, cvRound(std::min(view.engines_box.width, view.engines_box.height) / 100.)) | 1;
    detail::morphologyEx(gray, view.closed, cv::MORPH_CLOSE,
                         cv::getStructuringElement(cv::MORPH_RECT, {diameter, diameter}));
    cv::Mat contrast;
    cv::subtract(view.closed, gray, contrast);
    view.marks = (contrast > 32) & view.photo;
    checkCancelled(callbacks);
    return view;
}

cv::Mat maskOnGrid(const cv::Mat &analysis_mask, const PageProjection &projection,
                   const FlatGrid &grid) {
    Canvas canvas;
    canvas.origin = grid.origin;
    canvas.ppu = canvas.yppu = grid.ppu;
    canvas.size = grid.size;
    cv::Mat inverted;
    cv::bitwise_not(analysis_mask, inverted);
    cv::Mat packed;
    cv::merge(std::vector<cv::Mat>{inverted, inverted, inverted}, packed);
    const cv::Mat rendered = renderRows(packed, projection, 1., canvas, 0, canvas.size.height);
    cv::Mat channel;
    cv::extractChannel(rendered, channel, 0);
    cv::Mat result;
    cv::threshold(channel, result, 127, 255, cv::THRESH_BINARY_INV);
    return result;
}

cv::Mat polygonOnGrid(const std::vector<cv::Point2d> &flat, const FlatGrid &grid) {
    cv::Mat mask = cv::Mat::zeros(grid.size, CV_8U);
    constexpr int shift = 4;
    std::vector<cv::Point> points;
    for (const auto &point : flat) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y))
            continue;
        const auto at = grid.pixel(point);
        points.emplace_back(cvRound(at.x * (1 << shift)), cvRound(at.y * (1 << shift)));
    }
    if (points.size() >= 3)
        cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{points}, 255, cv::LINE_8, shift);
    return mask;
}

std::vector<float> sideProfile(const cv::Mat &mask, CropSide side) {
    const bool horizontal = horizontalSide(side);
    const int count = horizontal ? mask.cols : mask.rows;
    std::vector<float> profile(static_cast<std::size_t>(count),
                               std::numeric_limits<float>::quiet_NaN());
    if (mask.empty())
        return profile;
    if (!horizontal) {
        for (int y = 0; y < mask.rows; ++y) {
            const auto *row = mask.ptr<std::uint8_t>(y);
            if (side == CropSide::Left) {
                for (int x = 0; x < mask.cols; ++x)
                    if (row[x]) {
                        profile[static_cast<std::size_t>(y)] = float(x);
                        break;
                    }
            } else {
                for (int x = mask.cols - 1; x >= 0; --x)
                    if (row[x]) {
                        profile[static_cast<std::size_t>(y)] = float(x + 1);
                        break;
                    }
            }
        }
        return profile;
    }
    for (int y = 0; y < mask.rows; ++y) {
        const auto *row = mask.ptr<std::uint8_t>(y);
        for (int x = 0; x < mask.cols; ++x) {
            if (!row[x])
                continue;
            auto &value = profile[static_cast<std::size_t>(x)];
            if (side == CropSide::Top) {
                if (std::isnan(value))
                    value = float(y);
            } else {
                value = float(y + 1);
            }
        }
    }
    return profile;
}

std::vector<std::unique_ptr<EvidenceSource>> pageEvidenceSources(bool surface) {
    std::vector<std::unique_ptr<EvidenceSource>> sources;
    sources.push_back(std::make_unique<DocAlignerSource>());
    sources.push_back(std::make_unique<SamSource>(surface));
    return sources;
}
std::vector<std::unique_ptr<EvidenceSource>> contentEvidenceSources() {
    std::vector<std::unique_ptr<EvidenceSource>> sources;
    sources.push_back(std::make_unique<TextSource>());
    return sources;
}
bool pageModelsAvailable() {
    return models::docAlignerAvailability().available && models::samAvailability().available;
}
bool contentModelsAvailable() { return models::textAvailability().available; }

std::vector<Evidence> gatherEvidence(const std::vector<std::unique_ptr<EvidenceSource>> &sources,
                                     const EvidenceView &view, const PipelineCallbacks &callbacks,
                                     const std::vector<Evidence> &earlier) {
    std::mutex callback_mutex;
    const auto shared = serializedCallbacks(callbacks, callback_mutex);
    std::vector<std::optional<Evidence>> gathered(sources.size());
    for (;;) {
        std::vector<std::size_t> round;
        std::vector<std::vector<Evidence>> reads;
        for (std::size_t i = 0; i < sources.size(); ++i) {
            if (gathered[i])
                continue;
            const auto names = sources[i]->reads();
            const auto named = [&](const std::string &name) {
                return std::find(names.begin(), names.end(), name) != names.end();
            };
            bool ready = true;
            for (std::size_t j = 0; j < i && ready; ++j)
                ready = gathered[j] || !named(sources[j]->name());
            if (!ready)
                continue;
            std::vector<Evidence> read;
            for (const auto &evidence : earlier)
                if (named(evidence.source))
                    read.push_back(evidence);
            for (std::size_t j = 0; j < i; ++j)
                if (gathered[j] && named(gathered[j]->source))
                    read.push_back(*gathered[j]);
            round.push_back(i);
            reads.push_back(std::move(read));
        }
        if (round.empty())
            break;
        std::vector<Evidence> found(round.size());
        parallelTasks(static_cast<int>(round.size()), [&](int k) {
            const auto r = static_cast<std::size_t>(k);
            checkCancelled(shared);
            const auto start = std::chrono::steady_clock::now();
            found[r] = sources[round[r]]->gather({view, reads[r], shared});
            found[r].report["wall_seconds"] = secondsSince(start);
        });
        for (std::size_t r = 0; r < round.size(); ++r)
            gathered[round[r]] = std::move(found[r]);
    }
    std::vector<Evidence> result;
    for (auto &evidence : gathered)
        result.push_back(std::move(*evidence));
    return result;
}

Evidence outlineEvidence(const std::string &source, const std::vector<cv::Point2d> &flat,
                         const FlatGrid &grid, double confidence, const std::string &reason) {
    Evidence evidence;
    evidence.source = source;
    const cv::Mat mask = polygonOnGrid(flat, grid);
    if (cv::countNonZero(mask) == 0) {
        evidence.unavailable = "no page";
        return evidence;
    }
    evidence.available = true;
    RegionEvidence page;
    page.kind = "page";
    page.mask = mask;
    page.confidence = confidence;
    page.reason = reason;
    evidence.regions.push_back(page);
    for (const auto side : kCropSides)
        evidence.sides.push_back({side, sideProfile(mask, side), confidence, reason});
    return evidence;
}

std::size_t evidenceBytes(const PreparedEvidence &prepared) {
    const auto bytes = [](const cv::Mat &mat) { return mat.total() * mat.elemSize(); };
    std::size_t total = sizeof(PreparedEvidence) + bytes(prepared.view.bgr) +
                        bytes(prepared.view.photo) + bytes(prepared.view.closed) +
                        bytes(prepared.view.marks) + bytes(prepared.beyond_folds);
    for (const auto &evidence : prepared.evidence) {
        for (const auto &region : evidence.regions)
            total += bytes(region.mask);
        for (const auto &side : evidence.sides)
            total += side.profile.capacity() * sizeof(float);
    }
    return total;
}

nlohmann::json evidenceReport(const Evidence &evidence) {
    nlohmann::json report = evidence.report;
    report["source"] = evidence.source;
    report["available"] = evidence.available;
    if (!evidence.unavailable.empty())
        report["unavailable"] = evidence.unavailable;
    if (evidence.seconds > 0.)
        report["model_seconds"] = evidence.seconds;
    return report;
}
} // namespace dewarper::detail

namespace dewarper {
namespace {
struct CropPreparation {
    std::mutex mutex;
    std::unique_ptr<detail::TasksBeside> tasks;
    std::optional<bool> content;
    std::atomic<bool> stopping{false};
};
CropPreparation &cropPreparation() {
    static auto *const shared = new CropPreparation;
    return *shared;
}
} // namespace

void prepareCrops(bool content) {
    auto &preparation = cropPreparation();
    std::lock_guard<std::mutex> lock(preparation.mutex);
    if (preparation.tasks || preparation.stopping)
        return;
    preparation.tasks = std::make_unique<detail::TasksBeside>();
    preparation.content = content;
    preparation.tasks->run([&preparation] {
        if (preparation.stopping)
            return;
        try {
            cv::Mat lab;
            cv::cvtColor(cv::Mat(1, 1, CV_8UC3, cv::Scalar::all(0)), lab, cv::COLOR_BGR2Lab);
        } catch (...) {
        }
    });
    preparation.tasks->run([&preparation, content] {
        try {
            detail::models::prepareModels(content,
                                          [&preparation] { return preparation.stopping.load(); });
        } catch (...) {
        }
    });
}

std::optional<Message> detail::unloadedCropModels() {
    static std::atomic<bool> told{false};
    std::optional<bool> content;
    {
        auto &preparation = cropPreparation();
        std::lock_guard<std::mutex> lock(preparation.mutex);
        content = preparation.content;
    }
    if (!content || told)
        return std::nullopt;
    std::vector<models::Availability> needed{models::docAlignerAvailability(),
                                             models::samAvailability()};
    if (*content)
        needed.push_back(models::textAvailability());
    const auto failed = std::find_if(needed.begin(), needed.end(), [](const auto &model) {
        return !model.available && model.wanted;
    });
    if (failed == needed.end() || told.exchange(true))
        return std::nullopt;
    return Message("The crop models could not be loaded (%s); auto-crops use the image analysis "
                   "alone.",
                   failed->because);
}

void stopCropPreparation() {
    auto &preparation = cropPreparation();
    std::lock_guard<std::mutex> lock(preparation.mutex);
    preparation.stopping = true;
    if (preparation.tasks)
        preparation.tasks->wait();
}
} // namespace dewarper
