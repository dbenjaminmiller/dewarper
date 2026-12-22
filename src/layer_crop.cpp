#include "layer_crop.hpp"
#include "statistics.hpp"
#include "connected_components.hpp"
#include "content_material.hpp"
#include "content_occlusion.hpp"
#include "gpu_analysis.hpp"
#include "page_support.hpp"
#include "paper_marks.hpp"
#include "parallel.hpp"
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <mutex>

namespace dewarper::detail {
cv::Mat layerPageMask(const LayerMeasurements &layers) {
    cv::Mat table(1, 256, CV_8U, cv::Scalar(0)), mask;
    for (const auto layer : {Layer::Printed, Layer::Page, Layer::Handwriting, Layer::Stamp})
        table.at<std::uint8_t>(static_cast<int>(layer)) = 255;
    cv::LUT(layers.labels, table, mask);
    return mask;
}
namespace {
cv::Mat distanceInside(const cv::Mat &mask) {
    cv::Mat bordered, distance;
    cv::copyMakeBorder(mask, bordered, 1, 1, 1, 1, cv::BORDER_CONSTANT, cv::Scalar(0));
    cv::distanceTransform(bordered, distance, cv::DIST_L2, 3);
    return distance(cv::Rect(1, 1, mask.cols, mask.rows));
}

ClassicMarks classicMarks(const PrintedContent &content) {
    ClassicMarks marks;
    marks.dark_ink = content.diagnostics.value("ink_polarity", "dark") == "dark";
    marks.components = content.diagnostics.value("components", 0);
    if (content.diagnostics.contains("component_bounds"))
        for (const auto &box : content.diagnostics.at("component_bounds"))
            marks.boxes.emplace_back(box[0].get<int>(), box[1].get<int>(), box[2].get<int>(),
                                     box[3].get<int>());
    return marks;
}
void dropBlankPageTraces(cv::Mat &content, const cv::Mat &page,
                         const PipelineCallbacks &callbacks) {
    cv::Mat inside;
    cv::distanceTransform(page, inside, cv::DIST_L2, 3);
    const cv::Rect bounds = cv::boundingRect(page);
    const double band = std::max(3., .035 * std::min(bounds.width, bounds.height)),
                 resolution = std::max(1., std::min(bounds.width, bounds.height) / 1600.);
    cv::Mat labels, statistics, centres;
    const int count = cv::connectedComponentsWithStats(content, labels, statistics, centres, 8);
    std::vector<int> near_edge(count, 0);
    for (int y = 0; y < labels.rows; ++y) {
        if (y % 64 == 0)
            checkCancelled(callbacks);
        for (int x = 0; x < labels.cols; ++x)
            if (const int label = labels.at<int>(y, x); label && inside.at<float>(y, x) <= band)
                ++near_edge[label];
    }
    for (int y = 0; y < labels.rows; ++y) {
        if (y % 64 == 0)
            checkCancelled(callbacks);
        for (int x = 0; x < labels.cols; ++x)
            if (const int label = labels.at<int>(y, x)) {
                const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
                if (near_edge[label] > .6 * area || area < 50. * resolution * resolution)
                    content.at<std::uint8_t>(y, x) = 0;
            }
    }
}
} // namespace

cv::Mat layerContentMask(const LayerMeasurements &layers, bool include_handwriting,
                         bool assessed_blank, const PipelineCallbacks &callbacks) {
    checkCancelled(callbacks);
    cv::Mat content = layers.printed.clone();
    if (!layers.stamps.empty())
        content |= layers.stamps;
    const bool using_handwriting = include_handwriting || !cv::countNonZero(content);
    if (using_handwriting)
        content |= layers.handwriting;
    if (assessed_blank) {
        const cv::Mat page = layerPageMask(layers);
        dropBlankPageTraces(content, page, callbacks);
        if (!using_handwriting && !cv::countNonZero(content)) {
            content = layers.handwriting.clone();
            dropBlankPageTraces(content, page, callbacks);
        }
    }
    checkCancelled(callbacks);
    return content;
}

cv::Mat refineLayerContent(const cv::Mat &image, const cv::Mat &content, const cv::Mat &paper,
                           const cv::Mat &classic_support, bool frame_filled, json &diagnostics,
                           const PipelineCallbacks &callbacks) {
    checkCancelled(callbacks);
    if (content.type() != CV_8UC1 || paper.type() != CV_8UC1 || classic_support.type() != CV_8UC1 ||
        content.size() != paper.size() || content.size() != classic_support.size() ||
        image.size() != content.size() || (image.type() != CV_8UC1 && image.type() != CV_8UC3))
        throw std::invalid_argument("content ownership requires matching analysis images");
    cv::Mat result = content.clone();
    diagnostics = {{"method", "classic-corroborated exterior continuation"},
                   {"rejected_components", 0},
                   {"rejected_pixels", 0},
                   {"rejected", json::array()},
                   {"retained_samples", json::array()}};
    if (frame_filled || !cv::countNonZero(content)) {
        diagnostics["preserved_reason"] = frame_filled ? "frame-filled image" : "no content";
        return result;
    }
    const int paper_pixels = cv::countNonZero(paper);
    if (!paper_pixels || cv::countNonZero(content & paper) < .95 * cv::countNonZero(content)) {
        diagnostics["preserved_reason"] = "physical support disagrees with target ink";
        return result;
    }
    const auto bounds = cv::boundingRect(paper);
    const double resolution = std::max(1., std::min(bounds.width, bounds.height) / 1600.);
    const double edge_band = std::max(3., .025 * std::min(bounds.width, bounds.height));
    cv::Mat gray, smooth, difference, background, continuation;
    if (image.channels() == 3)
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else
        gray = image;
    detail::gaussianBlur(gray, smooth, {}, resolution);
    cv::absdiff(gray, smooth, difference);
    std::array<std::size_t, 256> histogram{};
    std::size_t samples = 0;
    for (int y = 0; y < gray.rows; y += 3) {
        if (y % 63 == 0)
            checkCancelled(callbacks);
        for (int x = 0; x < gray.cols; x += 3)
            if (paper.at<uchar>(y, x) && !content.at<uchar>(y, x)) {
                ++histogram[difference.at<uchar>(y, x)];
                ++samples;
            }
    }
    if (!samples) {
        diagnostics["preserved_reason"] = "no unmarked paper for noise measurement";
        return result;
    }
    std::size_t accumulated = 0;
    int median = 0;
    for (; median < 255; ++median) {
        accumulated += histogram[median];
        if (accumulated >= (samples + 1) / 2)
            break;
    }
    const double threshold = std::max(3., 2. * median / .6745);
    const int diameter = std::max(5, cvRound(std::min(bounds.width, bounds.height) / 50.)) | 1;
    detail::morphologyEx(smooth, background, cv::MORPH_CLOSE,
                         cv::getStructuringElement(cv::MORPH_RECT, {diameter, diameter}));
    cv::subtract(background, smooth, continuation);
    cv::threshold(continuation, continuation, threshold, 255, cv::THRESH_BINARY);
    checkCancelled(callbacks);
    cv::Mat material_labels, material_stats, centers;
    const int material_count = detail::connectedComponentsWithStats(continuation, material_labels,
                                                                    material_stats, centers, 8);
    std::vector<int> exterior(material_count, 0), interior(material_count, 0);
    for (int y = 0; y < gray.rows; ++y) {
        if (y % 64 == 0)
            checkCancelled(callbacks);
        const auto *ml = material_labels.ptr<int>(y);
        const auto *pp = paper.ptr<uchar>(y);
        const bool border_y = y == 0 || y == gray.rows - 1;
        for (int x = 0; x < gray.cols; ++x)
            if (const int label = ml[x]) {
                if (!pp[x] || border_y || x == 0 || x == gray.cols - 1)
                    ++exterior[label];
                else
                    ++interior[label];
            }
    }
    const cv::Mat distance = distanceInside(paper);
    cv::Mat labels, statistics;
    const int count = detail::connectedComponentsWithStats(content, labels, statistics, centers, 8);
    std::vector<int> classic(count, 0), near_edge(count, 0);
    std::vector<ContentMaterial> materials(count);
    for (int y = 0; y < gray.rows; ++y) {
        if (y % 64 == 0)
            checkCancelled(callbacks);
        const auto *lp = labels.ptr<int>(y);
        const auto *cs = classic_support.ptr<uchar>(y);
        const auto *dp = distance.ptr<float>(y);
        const auto *ml = material_labels.ptr<int>(y);
        for (int x = 0; x < gray.cols; ++x)
            if (const int label = lp[x]) {
                classic[label] += cs[x] != 0;
                near_edge[label] += dp[x] <= edge_band;
                materials[label].observe(ml[x]);
            }
    }
    for (int y = 0; y < gray.rows; ++y) {
        if (y % 64 == 0)
            checkCancelled(callbacks);
        const auto *lp = labels.ptr<int>(y);
        const auto *ml = material_labels.ptr<int>(y);
        for (int x = 0; x < gray.cols; ++x)
            if (const int label = lp[x])
                materials[label].verify(ml[x]);
    }
    std::vector<uchar> keep(count, 255);
    keep[0] = 0;
    int rejected = 0, rejected_pixels = 0;
    json retained_counts = json::object();
    for (int label = 1; label < count; ++label) {
        if (label % 64 == 0)
            checkCancelled(callbacks);
        const cv::Rect box = componentBox(statistics, label);
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        const char *reason = classic[label]                 ? "classic corroboration"
                             : near_edge[label] < .8 * area ? "interior mark"
                                                            : "unproven exterior ownership";
        const int chosen = materials[label].candidate, shared = materials[label].overlap;
        const bool boundary_material =
            chosen && !classic[label] && near_edge[label] >= .8 * area && shared >= .8 * area &&
            exterior[chosen] >= std::max(3., .25 * area) && interior[chosen] < .10 * paper_pixels &&
            material_stats.at<int>(chosen, cv::CC_STAT_AREA) >= 3. * area &&
            std::max(material_stats.at<int>(chosen, cv::CC_STAT_WIDTH),
                     material_stats.at<int>(chosen, cv::CC_STAT_HEIGHT)) >=
                3. * std::max(box.width, box.height);
        const json rectangle = {box.x, box.y, box.width, box.height};
        if (boundary_material) {
            keep[label] = 0;
            ++rejected;
            rejected_pixels += area;
            if (diagnostics["rejected"].size() < 128)
                diagnostics["rejected"].push_back(
                    {{"bounds", rectangle},
                     {"pixels", area},
                     {"reason", "exterior-connected material"},
                     {"shared_material_pixels", shared},
                     {"exterior_pixels", exterior[chosen]},
                     {"material_pixels", material_stats.at<int>(chosen, cv::CC_STAT_AREA)}});
        } else {
            retained_counts[reason] = retained_counts.value(reason, 0) + 1;
            if (!classic[label] && diagnostics["retained_samples"].size() < 64)
                diagnostics["retained_samples"].push_back(
                    {{"bounds", rectangle}, {"pixels", area}, {"reason", reason}});
        }
    }
    parallelChunks(result.rows, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *lp = labels.ptr<int>(y);
            auto *rp = result.ptr<uchar>(y);
            for (int x = 0; x < result.cols; ++x)
                rp[x] = keep[lp[x]];
        }
    });
    diagnostics["noise_sigma"] = median / .6745;
    diagnostics["continuation_threshold"] = threshold;
    diagnostics["edge_band_pixels"] = edge_band;
    diagnostics["rejected_components"] = rejected;
    diagnostics["rejected_pixels"] = rejected_pixels;
    diagnostics["retained_reasons"] = std::move(retained_counts);
    return result;
}

cv::Mat corroboratedAmbiguousPrint(const cv::Mat &ambiguous, const cv::Mat &layer_page,
                                   const cv::Mat &physical_page, const cv::Mat &classic_support,
                                   json &diagnostics, const PipelineCallbacks &callbacks) {
    checkCancelled(callbacks);
    if (ambiguous.type() != CV_8UC1 || layer_page.type() != CV_8UC1 ||
        physical_page.type() != CV_8UC1 || classic_support.type() != CV_8UC1 ||
        ambiguous.size() != layer_page.size() || ambiguous.size() != physical_page.size() ||
        ambiguous.size() != classic_support.size())
        throw std::invalid_argument("ambiguous print requires matching analysis masks");
    cv::Mat result(ambiguous.size(), CV_8U, cv::Scalar(0));
    diagnostics = {{"admitted_components", 0}, {"admitted_pixels", 0}, {"samples", json::array()}};
    if (!cv::countNonZero(ambiguous))
        return result;
    const cv::Mat distance = distanceInside(layer_page & physical_page);
    const double interior_margin = std::max(2., .002 * std::min(ambiguous.cols, ambiguous.rows));
    cv::Mat labels, statistics, centers;
    const int count = cv::connectedComponentsWithStats(ambiguous, labels, statistics, centers, 8);
    std::vector<int> corroborated(count, 0), safely_inside(count, 0);
    for (int y = 0; y < labels.rows; ++y) {
        if (y % 64 == 0)
            checkCancelled(callbacks);
        for (int x = 0; x < labels.cols; ++x)
            if (const int label = labels.at<int>(y, x)) {
                corroborated[label] += classic_support.at<uchar>(y, x) != 0;
                safely_inside[label] += distance.at<float>(y, x) > interior_margin;
            }
    }
    std::vector<uchar> accept(count, 0);
    int admitted = 0, pixels = 0;
    for (int label = 1; label < count; ++label) {
        if (label % 64 == 0)
            checkCancelled(callbacks);
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        accept[label] = corroborated[label] >= .8 * area && safely_inside[label] == area ? 255 : 0;
        if (accept[label]) {
            ++admitted;
            pixels += area;
        }
        const cv::Rect box = componentBox(statistics, label);
        if (diagnostics["samples"].size() < 128)
            diagnostics["samples"].push_back(
                {{"bounds", {box.x, box.y, box.width, box.height}},
                 {"pixels", area},
                 {"classic_supported_pixels", corroborated[label]},
                 {"interior_pixels", safely_inside[label]},
                 {"reason", accept[label] ? "corroborated unresolved same-pigment mark"
                            : safely_inside[label] != area
                                ? "unproven sheet ownership"
                                : "insufficient classic corroboration"}});
    }
    for (int y = 0; y < labels.rows; ++y) {
        if (y % 64 == 0)
            checkCancelled(callbacks);
        for (int x = 0; x < labels.cols; ++x)
            result.at<uchar>(y, x) = accept[labels.at<int>(y, x)];
    }
    diagnostics["admitted_components"] = admitted;
    diagnostics["admitted_pixels"] = pixels;
    diagnostics["interior_margin_analysis_px"] = interior_margin;
    return result;
}

cv::Mat corroborateNewStandalonePrint(const cv::Mat &content, const cv::Mat &printed,
                                      const cv::Mat &unresolved, const cv::Mat &layer_page,
                                      const cv::Mat &physical_page, const cv::Mat &classic_support,
                                      const std::vector<cv::Point> &reference_outline,
                                      bool light_ink, json &diagnostics,
                                      const PipelineCallbacks &callbacks) {
    checkCancelled(callbacks);
    for (const auto *mask :
         {&content, &printed, &unresolved, &layer_page, &physical_page, &classic_support})
        if (mask->type() != CV_8UC1 || mask->size() != content.size())
            throw std::invalid_argument("standalone print requires matching analysis masks");
    cv::Mat result = content.clone();
    diagnostics = {{"rejected_components", 0}, {"rejected_pixels", 0}, {"samples", json::array()}};
    if (light_ink || reference_outline.size() < 3) {
        diagnostics["preserved_reason"] = light_ink ? "light original ink" : "no original page";
        return result;
    }
    if (std::any_of(reference_outline.begin(), reference_outline.end(), [](cv::Point p) {
            return std::abs(double(p.x)) > 1e7 || std::abs(double(p.y)) > 1e7;
        })) {
        diagnostics["preserved_reason"] = "invalid original page";
        return result;
    }
    cv::Mat original(content.size(), CV_8U, cv::Scalar(0));
    cv::fillPoly(original, std::vector<std::vector<cv::Point>>{reference_outline}, cv::Scalar(255));
    if (!cv::countNonZero(printed & original)) {
        diagnostics["preserved_reason"] = "no original-area print reference";
        return result;
    }
    const cv::Mat distance = distanceInside(layer_page & physical_page);
    const double interior_margin = std::max(2., .002 * std::min(content.cols, content.rows));
    cv::Mat labels, statistics, centers;
    const int count = cv::connectedComponentsWithStats(printed, labels, statistics, centers, 8);
    std::vector<int> ambiguous(count, 0), established(count, 0), classic(count, 0),
        interior(count, 0);
    for (int y = 0; y < labels.rows; ++y) {
        if (y % 64 == 0)
            checkCancelled(callbacks);
        const auto *label = labels.ptr<int>(y);
        const auto *u = unresolved.ptr<uchar>(y), *o = original.ptr<uchar>(y),
                   *c = classic_support.ptr<uchar>(y);
        const auto *d = distance.ptr<float>(y);
        for (int x = 0; x < labels.cols; ++x)
            if (const int k = label[x]) {
                ambiguous[k] += u[x] != 0;
                established[k] += o[x] != 0;
                classic[k] += c[x] != 0;
                interior[k] += d[x] > interior_margin;
            }
    }
    for (int label = 1; label < count; ++label) {
        if (label % 64 == 0)
            checkCancelled(callbacks);
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        if (ambiguous[label] == area && established[label] == area && !classic[label]) {
            diagnostics["preserved_reason"] = "classic misses established unresolved print";
            return result;
        }
    }
    std::vector<uchar> reject(count, 0);
    int rejected = 0;
    for (int label = 1; label < count; ++label) {
        if (label % 64 == 0)
            checkCancelled(callbacks);
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        if (ambiguous[label] != area || established[label])
            continue;
        reject[label] = !classic[label] && interior[label] == area;
        rejected += reject[label] != 0;
        const cv::Rect box = componentBox(statistics, label);
        if (diagnostics["samples"].size() < 128)
            diagnostics["samples"].push_back(
                {{"bounds", {box.x, box.y, box.width, box.height}},
                 {"pixels", area},
                 {"classic_supported_pixels", classic[label]},
                 {"interior_pixels", interior[label]},
                 {"reason", reject[label]    ? "new unresolved print lacks classic corroboration"
                            : classic[label] ? "classic corroboration"
                                             : "uncertain sheet ownership"}});
    }
    int removed = 0;
    for (int y = 0; y < result.rows; ++y) {
        if (y % 64 == 0)
            checkCancelled(callbacks);
        const auto *label = labels.ptr<int>(y);
        auto *out = result.ptr<uchar>(y);
        for (int x = 0; x < result.cols; ++x)
            if (reject[label[x]] && out[x]) {
                out[x] = 0;
                ++removed;
            }
    }
    diagnostics["rejected_components"] = rejected;
    diagnostics["rejected_pixels"] = removed;
    diagnostics["interior_margin_analysis_px"] = interior_margin;
    return result;
}

cv::Mat layerContentCropMask(const Document &document, const PageResult &fit,
                             const LayerMeasurements &layers, bool include_handwriting,
                             const PaperOutline *paper, const PipelineCallbacks &callbacks,
                             json *diagnostics, PreparedRenderPage *prepared) {
    const bool assessed_blank = assessedBlankForContentCrop(fit, document);
    auto content = layerContentMask(layers, include_handwriting, assessed_blank, callbacks);
    const auto page = layerPageMask(layers);
    json decisions = {
        {"negative_filter", {{"status", "not applied"}, {"reason", "no reliable classic paper"}}}};
    cv::Mat image;
    const auto pixels = [&]() -> const cv::Mat & {
        if (image.empty())
            image = analysisPixels(document);
        return image;
    };
    std::shared_ptr<const ClassicMarks> classic_marks;
    const bool exterior_color_evidence =
        paper && std::isfinite(paper->confidence) && paper->confidence >= .85 &&
        !paper->diagnostics.value("frame_filled", false) &&
        !paper->diagnostics.contains("target_paper_on_sheet") && !paper->observed_mask.empty() &&
        paper->observed_mask.type() == CV_8UC1 && paper->observed_mask.size() == content.size() &&
        cv::countNonZero(paper->observed_mask);
    const auto filter = [&](cv::Mat content, bool apply_print_policy, json &decisions) {
        const auto finish = [&](cv::Mat result) {
            if (exterior_color_evidence && cv::countNonZero(result))
                result = removeExteriorColorContent(pixels(), result, page, paper->observed_mask,
                                                    decisions["exterior_color"], callbacks);
            checkCancelled(callbacks);
            const int before = cv::countNonZero(result);
            result &= page;
            decisions["page_ownership"] = {{"excluded_pixels", before - cv::countNonZero(result)}};
            return result;
        };
        if (!paper || !std::isfinite(paper->confidence) || paper->confidence < .70 ||
            paper->boundary.size() < 3 || paper->diagnostics.contains("target_paper_on_sheet"))
            return finish(std::move(content));
        const double target_coverage = paper->diagnostics.value("target_reference_coverage", 0.);
        bool reliable_negative = paper->confidence >= .85 && std::isfinite(target_coverage) &&
                                 target_coverage >= .95 &&
                                 !paper->diagnostics.value("frame_filled", false);
        for (const auto side : {"left", "right", "top", "bottom"})
            reliable_negative =
                reliable_negative && hasMeasuredPaperSide(paper->diagnostics, side, content.size());
        if (!reliable_negative)
            decisions["negative_filter"]["reason"] = "insufficient observed boundary evidence";
        cv::Mat recoverable;
        if (apply_print_policy && !include_handwriting && !assessed_blank &&
            !layers.ambiguous_print.empty() && cv::countNonZero(layers.printed))
            recoverable = layers.ambiguous_print & ~layers.printed;
        const bool recover_print = !recoverable.empty() && cv::countNonZero(recoverable);
        const bool refine_new_print = apply_print_policy && !include_handwriting &&
                                      !assessed_blank && exterior_color_evidence &&
                                      layers.crop_reference_outline.size() >= 3 &&
                                      !layers.ambiguous_print.empty() &&
                                      cv::countNonZero(layers.ambiguous_print & layers.printed);
        if (!reliable_negative && !recover_print && !refine_new_print)
            return finish(std::move(content));
        std::vector<cv::Point> polygon;
        for (const auto &point : paper->boundary) {
            if (!finite(point) || std::abs(point.x) > 1e7 || std::abs(point.y) > 1e7)
                return finish(std::move(content));
            polygon.emplace_back(cvRound(point.x), cvRound(point.y));
        }
        cv::Mat physical(content.size(), CV_8U, cv::Scalar(0));
        cv::fillPoly(physical, std::vector<std::vector<cv::Point>>{polygon}, cv::Scalar(255));
        if (!paper->observed_mask.empty()) {
            if (paper->observed_mask.type() != CV_8UC1 ||
                paper->observed_mask.size() != content.size())
                throw std::invalid_argument("measured paper ownership has the wrong analysis size");
            physical &= paper->observed_mask;
        }
        checkCancelled(callbacks);
        const auto &source = pixels();
        if (!classic_marks) {
            const auto detect = [&] {
                return classicMarks(detectPrintedContent(source, *paper, false));
            };
            bool own_paper = false;
            if (prepared) {
                std::lock_guard<std::mutex> lock(prepared->mutex);
                own_paper = paper == prepared->paper.get();
            }
            classic_marks =
                own_paper ? cachedMeasurement(*prepared, prepared->layer_classic_marks, detect)
                          : std::make_shared<const ClassicMarks>(detect());
        }
        const auto &classic = *classic_marks;
        checkCancelled(callbacks);
        if (!classic.dark_ink) {
            decisions["negative_filter"]["reason"] = "light original ink retains layer evidence";
            if (refine_new_print)
                decisions["new_print_confidence"]["preserved_reason"] = "light original ink";
            return finish(std::move(content));
        }
        cv::Mat corroborated(content.size(), CV_8U, cv::Scalar(0));
        for (const auto &bounds : classic.boxes) {
            const auto clipped = bounds & cv::Rect({}, content.size());
            if (!clipped.empty())
                corroborated(clipped).setTo(255);
        }
        auto refined = reliable_negative
                           ? refineLayerContent(source, content, physical, corroborated, false,
                                                decisions, callbacks)
                           : content;
        if (reliable_negative)
            decisions["negative_filter"] = {{"status", "evaluated"}};
        if (recover_print) {
            json recovery;
            refined |= corroboratedAmbiguousPrint(recoverable, page, physical, corroborated,
                                                  recovery, callbacks);
            decisions["ambiguous_print_recovery"] = std::move(recovery);
        }
        if (refine_new_print)
            refined = corroborateNewStandalonePrint(
                refined, layers.printed, layers.ambiguous_print, page, physical, corroborated,
                layers.crop_reference_outline, false, decisions["new_print_confidence"], callbacks);
        decisions["classic_components"] = classic.components;
        return finish(std::move(refined));
    };
    auto result = filter(std::move(content), true, decisions);
    if (!include_handwriting && !cv::countNonZero(result) && cv::countNonZero(layers.printed) &&
        cv::countNonZero(layers.handwriting)) {
        checkCancelled(callbacks);
        cv::Mat fallback = layers.handwriting & ~layers.printed;
        if (assessed_blank)
            dropBlankPageTraces(fallback, page, callbacks);
        json fallback_decisions = {
            {"negative_filter",
             {{"status", "not applied"}, {"reason", "no reliable classic paper"}}}};
        const int before = cv::countNonZero(fallback);
        result = filter(std::move(fallback), false, fallback_decisions);
        fallback_decisions["input_pixels_after_blank_traces"] = before;
        fallback_decisions["accepted_pixels"] = cv::countNonZero(result);
        decisions["handwriting_fallback"] = std::move(fallback_decisions);
    }
    if (diagnostics)
        *diagnostics = std::move(decisions);
    return result;
}

int recoverFrameText(const DocumentEvidence &evidence, const cv::Mat &gray, const cv::Mat &page,
                     cv::Mat &marks) {
    if (evidence.reference_boundary != "printed border" || evidence.page_edges.size() != 4)
        return 0;
    std::vector<cv::Point2f> points, frame;
    for (const auto &[name, edge] : evidence.page_edges)
        for (auto p : edge)
            if (finite(p))
                points.emplace_back(p);
    if (points.size() < 16)
        return 0;
    cv::convexHull(points, frame);
    const auto bounds = cv::boundingRect(frame);
    const double width = bounds.width;
    const int reach = std::max(10, cvRound(.038 * width));
    int count = 0;
    for (const auto &row : evidence.text_baselines) {
        if (row.size() < 7 || row.back().x - row.front().x < .12 * width ||
            !std::all_of(row.begin(), row.end(), [](auto p) { return finite(p); }))
            continue;
        std::vector<cv::Point> line;
        int beyond = 0;
        std::vector<double> gaps;
        for (auto p : row) {
            line.emplace_back(p);
            const double gap = -cv::pointPolygonTest(frame, p, true);
            gaps.push_back(gap);
            if (gap > .005 * width && gap < .13 * width)
                ++beyond;
        }
        if (beyond * 4 < 3 * static_cast<int>(row.size()) ||
            row.front().x < bounds.x - .01 * width || row.back().x > bounds.br().x + .01 * width ||
            std::abs(gaps.front() - gaps.back()) >
                .012 * width + .019 * (row.back().x - row.front().x))
            continue;
        const cv::Rect box = cv::boundingRect(line);
        const auto region = (box + cv::Size(2 * reach, 2 * reach) - cv::Point(reach, reach)) &
                            cv::Rect({}, gray.size());
        if (region.empty() || box.height > .08 * width)
            continue;
        const int direction = box.y < bounds.y + bounds.height / 2 ? 1 : -1;
        bool separated = false;
        std::vector<double> tones;
        for (int k = 0; k < 16; ++k) {
            std::vector<double> samples;
            for (std::size_t i = 0; i < line.size(); ++i) {
                auto p = line[i];
                p.y += direction * cvRound(gaps[i] * (.10 + .05 * k));
                const int radius = std::max(2, cvRound(.018 * width));
                if (p.y < 0 || p.y >= gray.rows || p.x < radius || p.x + radius >= gray.cols)
                    continue;
                const auto *first = gray.ptr<uchar>(p.y) + p.x - radius;
                samples.push_back(*std::max_element(first, first + 2 * radius + 1));
            }
            if (samples.size() * 2 < line.size()) {
                separated = true;
                break;
            }
            tones.push_back(upperMedianOrZero(std::move(samples)));
        }
        if (separated || *std::max_element(tones.begin(), tones.end()) -
                                 *std::min_element(tones.begin(), tones.end()) >
                             55.)
            continue;
        cv::Mat ink, labels, stats, centers;
        cv::adaptiveThreshold(gray(region), ink, 255, cv::ADAPTIVE_THRESH_MEAN_C,
                              cv::THRESH_BINARY_INV, reach | 1, 21.);
        if (!page.empty())
            ink &= page(region);
        const int n = cv::connectedComponentsWithStats(ink, labels, stats, centers);
        std::vector<cv::Rect> glyphs;
        std::vector<int> ids;
        for (int i = 1; i < n; ++i) {
            const auto *s = stats.ptr<int>(i);
            const cv::Rect r{s[0], s[1], s[2], s[3]};
            if (r.height < .003 * width || r.height >= reach || r.width > 2 * r.height ||
                r.width < .06 * r.height || s[4] < .09 * r.area() || s[4] > .95 * r.area())
                continue;
            const cv::Point2d center = r.tl() + region.tl();
            if (std::none_of(row.begin(), row.end(), [&](auto p) {
                    return std::abs(p.x - center.x - .5 * r.width) < .35 * r.height &&
                           std::abs(p.y - center.y - .5 * r.height) < .84 * r.height;
                }))
                continue;
            glyphs.push_back(r);
            ids.push_back(i);
        }
        if (glyphs.size() < 6 || glyphs.size() * 2 < row.size())
            continue;
        std::vector<double> heights;
        for (auto r : glyphs)
            heights.push_back(r.height);
        const double median = upperMedianOrZero(std::move(heights));
        const auto aligned = [&](auto r) {
            return r.height >= .56 * median && r.height <= 1.65 * median;
        };
        if (std::count_if(glyphs.begin(), glyphs.end(), aligned) * 4 <
            3 * static_cast<int>(glyphs.size()))
            continue;
        for (std::size_t i = 0; i < glyphs.size(); ++i) {
            const auto &r = glyphs[i];
            if (aligned(r))
                marks(r + region.tl()).setTo(255, labels(r) == ids[i]);
        }
        ++count;
    }
    return count;
}

bool includeFrameText(const DocumentEvidence &evidence, const cv::Mat &gray, cv::Mat &mask,
                      const cv::Mat &blocked) {
    if (evidence.reference_boundary != "printed border" || evidence.text_baselines.empty() ||
        evidence.page_edges.size() != 4)
        return false;
    cv::Mat letters = cv::Mat::zeros(gray.size(), CV_8U);
    if (!recoverFrameText(evidence, gray, {}, letters) || !cv::countNonZero(letters & ~mask))
        return false;
    std::vector<cv::Point> points, hull;
    cv::findNonZero(letters, points);
    for (const auto &[name, edge] : evidence.page_edges)
        for (auto point : edge)
            if (finite(point))
                points.emplace_back(point);
    cv::convexHull(points, hull);
    cv::Mat extended = cv::Mat::zeros(gray.size(), CV_8U);
    cv::fillConvexPoly(extended, hull, 255);
    const int pad = std::max(1, cvRound(.008 * std::min(gray.rows, gray.cols)));
    cv::dilate(extended, extended,
               cv::getStructuringElement(cv::MORPH_RECT, {2 * pad + 1, 2 * pad + 1}));
    if (!blocked.empty() && cv::countNonZero(extended & blocked & ~mask))
        return false;
    const int area = cv::countNonZero(extended);
    if (area < .25 * mask.total() || cv::countNonZero(extended & mask) < .76 * area ||
        !cv::countNonZero(letters & extended & ~mask))
        return false;
    mask |= extended;
    return true;
}

PreparedContentCrop measureLayerContent(const Document &document, const PageResult &fit,
                                        const LayerMeasurements &layers,
                                        const PageProjection &projection, bool include_handwriting,
                                        const PaperOutline *paper, bool within_paper,
                                        const PipelineCallbacks &callbacks,
                                        PreparedRenderPage *prepared) {
    const bool assessed_blank = assessedBlankForContentCrop(fit, document);
    json ownership;
    auto mask = layerContentCropMask(document, fit, layers, include_handwriting, paper, callbacks,
                                     &ownership, prepared);
    checkCancelled(callbacks);
    cv::Mat page = layerPageMask(layers);
    if (within_paper && paper && paper->boundary.size() >= 3) {
        std::vector<cv::Point> polygon;
        for (const auto &point : paper->boundary)
            polygon.emplace_back(cvRound(point.x), cvRound(point.y));
        cv::Mat within = cv::Mat::zeros(mask.size(), CV_8U);
        cv::fillPoly(within, std::vector<std::vector<cv::Point>>{polygon}, cv::Scalar(255));
        mask &= within;
        page &= within;
        ownership["within_paper"] = true;
    }
    int foreign_objects = 0, shiny_objects = 0, hands = 0, edge_objects = 0;
    bool traces_only = false;
    cv::Rect content_mark;
    if (cv::countNonZero(mask)) {
        const cv::Mat gray = grayPixels(document);
        const cv::Rect bounds = cv::boundingRect(page);
        const double resolution = std::max(1., std::min(bounds.width, bounds.height) / 1600.);
        std::array<std::size_t, 256> histogram{};
        std::size_t samples = 0;
        for (int y = bounds.y; y < bounds.br().y; y += 2)
            for (int x = bounds.x; x < bounds.br().x; x += 2)
                if (page.at<std::uint8_t>(y, x) && !mask.at<std::uint8_t>(y, x)) {
                    ++histogram[gray.at<std::uint8_t>(y, x)];
                    ++samples;
                }
        double paper_brightness = 255., paper_bright = 255.;
        for (std::size_t value = 0, below = 0; value < 256; ++value) {
            below += histogram[value];
            if (below >= samples / 2 && paper_brightness == 255.)
                paper_brightness = static_cast<double>(value);
            if (below >= samples - samples / 10) {
                paper_bright = static_cast<double>(value);
                break;
            }
        }
        const double edge_band = std::max(3., .025 * std::min(bounds.width, bounds.height));
        auto components = markComponents(mask);
        cv::Mat objects = shinyMarks(gray, mask, paper_brightness, paper_bright,
                                     cvRound(resolution * resolution * 100.), &components);
        if (cv::countNonZero(objects)) {
            cv::Mat object_labels;
            shiny_objects = cv::connectedComponents(objects, object_labels, 8) - 1;
        }
        const cv::Mat distance = edgeDistance(page);
        objects |= warmOcclusions(analysisPixels(document), page, distance, bounds, &hands);
        if (!paper || !paper->diagnostics.value("frame_filled", false))
            objects |= edgeObjects(mask, page, edge_band, &edge_objects, &components, &distance);
        if (cv::countNonZero(objects)) {
            cv::Mat object_labels;
            foreign_objects = cv::connectedComponents(objects & mask, object_labels, 8) - 1;
            mask.setTo(0, objects);
            if (foreign_objects)
                components = markComponents(mask);
        }
        checkCancelled(callbacks);
        traces_only = tracesOnly(gray, mask, page, paper_brightness, edge_band, &content_mark,
                                 &components, &distance);
        if (traces_only)
            mask.setTo(0);
    }
    if (fit.staves.empty() && fit.evidence && !traces_only && !assessed_blank) {
        const int rows = recoverFrameText(*fit.evidence, grayPixels(document), page, mask);
        if (rows)
            ownership["exterior_print_rows"] = rows;
    }
    const auto samplesOf = [&](const cv::Mat &marks) {
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(marks, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        std::vector<cv::Point2d> points;
        const int step = std::max(4, std::max(marks.cols, marks.rows) / 320);
        for (const auto &contour : contours) {
            auto previous = contour.back();
            for (const auto &point : contour) {
                const auto delta = point - previous;
                const int length = std::max(std::abs(delta.x), std::abs(delta.y));
                for (int i = step; i < length; i += step)
                    points.push_back((cv::Point2d(previous) +
                                      cv::Point2d(delta) * (static_cast<double>(i) / length)) /
                                     document.analysis_scale);
                points.push_back(cv::Point2d(point) / document.analysis_scale);
                previous = point;
            }
        }
        return points;
    };
    checkCancelled(callbacks);
    PreparedContentCrop result;
    bool long_rules = false;
    result.content.boundary = samplesOf(mask);
    if (!result.content.boundary.empty()) {
        const cv::Rect bounds = cv::boundingRect(page);
        cv::Mat unprotected = longRules(mask, std::max(20, cvRound(.2 * bounds.width)));
        long_rules = cv::countNonZero(unprotected) > 0;
        unprotected |= loneSpecks(mask, page, nullptr);
        if (cv::countNonZero(unprotected)) {
            cv::Mat notation;
            cv::bitwise_and(mask, ~unprotected, notation);
            result.content.notation_boundary = samplesOf(notation);
        }
    }
    json from_paper;
    if (paper && paper->boundary.size() >= 3 && !paper->diagnostics.value("frame_filled", false)) {
        const double page_area = cv::countNonZero(page);
        const cv::Rect sliver = cv::countNonZero(mask) ? cv::boundingRect(mask) : cv::Rect();
        if (page_area > 0 && sliver.area() < .002 * page_area) {
            checkCancelled(callbacks);
            auto source_paper = *paper;
            source_paper.observed_mask.release();
            for (auto &point : source_paper.boundary)
                point /= document.analysis_scale;
            for (auto &point : source_paper.content_boundary)
                point /= document.analysis_scale;
            source_paper.uncertainty_px /= document.analysis_scale;
            const auto classic =
                detectPrintedContent(sourceImage(document).bgr, source_paper, assessed_blank);
            std::vector<cv::Point2f> region;
            for (const auto &point : layers.outline)
                region.emplace_back(static_cast<float>(point.x / document.analysis_scale),
                                    static_cast<float>(point.y / document.analysis_scale));
            const auto within = [&](const std::vector<cv::Point2d> &points) {
                std::vector<cv::Point2d> kept;
                for (const auto &point : points)
                    if (region.size() >= 3 &&
                        cv::pointPolygonTest(
                            region,
                            cv::Point2f(static_cast<float>(point.x), static_cast<float>(point.y)),
                            false) >= 0)
                        kept.push_back(point);
                return kept;
            };
            const auto marks = within(classic.boundary);
            const int components = classic.diagnostics.value("components", 0);
            cv::Rect2d box;
            if (!marks.empty()) {
                cv::Point2d low = marks.front(), high = marks.front();
                for (const auto &point : marks) {
                    low.x = std::min(low.x, point.x);
                    low.y = std::min(low.y, point.y);
                    high.x = std::max(high.x, point.x);
                    high.y = std::max(high.y, point.y);
                }
                box = cv::Rect2d(low, high);
            }
            const double box_area = box.area() * document.analysis_scale * document.analysis_scale;
            from_paper = {{"paper_marks", marks.size()},
                          {"paper_components", components},
                          {"box_fraction_of_page", box_area / page_area},
                          {"taken", false}};
            if (marks.size() >= 8 && components >= 6 && box_area <= .25 * page_area &&
                box_area > sliver.area()) {
                result.content.boundary = marks;
                result.content.notation_boundary = within(classic.notation_boundary);
                from_paper["taken"] = true;
            }
        }
    }
    result.content.diagnostics = {
        {"source", "layers"},
        {"handwriting", include_handwriting},
        {"blank_assessment_hint", assessed_blank},
        {"foreign_objects", foreign_objects},
        {"foreign_object_kinds",
         {{"shiny", shiny_objects}, {"skin", hands}, {"at_edge", edge_objects}}},
        {"traces_only", traces_only},
        {"content_mark_analysis",
         content_mark.empty()
             ? json()
             : json{content_mark.x, content_mark.y, content_mark.width, content_mark.height}},
        {"long_rules", long_rules},
        {"content_from_paper_detection", std::move(from_paper)},
        {"ownership", std::move(ownership)},
        {"layers", layers.diagnostics}};
    if (fit.evidence && !result.content.boundary.empty()) {
        for (const auto &line : fit.evidence->reference_lines) {
            if (line.name.rfind("dotted_frame_", 0) != 0 || line.points.size() < 16)
                continue;
            const auto delta = line.points.back() - line.points.front();
            const double radius = .29 * cv::norm(delta) / (line.points.size() - 1);
            const cv::Point2d flank =
                line.orientation ? cv::Point2d(0., radius) : cv::Point2d(radius, 0.);
            for (const auto &p : line.points)
                for (auto edge : {p - flank, p + flank}) {
                    const auto point = edge / document.analysis_scale;
                    result.content.boundary.push_back(point);
                    if (!result.content.notation_boundary.empty())
                        result.content.notation_boundary.push_back(point);
                }
        }
    }
    if (!result.content.boundary.empty()) {
        result.geometry = measureContentCrop(result.content, projection, document.analysis_scale);
        std::vector<cv::Point2d>().swap(result.content.boundary);
        std::vector<cv::Point2d>().swap(result.content.notation_boundary);
    }
    checkCancelled(callbacks);
    return result;
}
} // namespace dewarper::detail
