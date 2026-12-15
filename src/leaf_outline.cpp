#include "dewarper/leaf_outline.hpp"
#include "dewarper/layer_separation.hpp"
#include "dewarper/paper_detection.hpp"
#include "page_support.hpp"
#include "pipeline_internal.hpp"
#include "render_cache.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <memory>

namespace dewarper {
namespace {
LeafOutline analysisLeaf(const Document &document, std::size_t page,
                         const PipelineCallbacks &callbacks) {
    using namespace detail;
    const auto prepared = preparedPage(*document.render_cache, document, page, callbacks);
    std::shared_ptr<const PaperOutline> physical;
    try {
        physical = cachedMeasurement(
            *prepared, prepared->paper, [&] { return measureCropPaper(document, page, callbacks); },
            callbacks);
    } catch (const PaperAreaNotFound &) {
    }
    const auto layers = cachedLayers(*prepared, callbacks, [&] {
        return measureLayersWithPaper(document, page, physical.get(), callbacks);
    });
    if (layers->outline.size() < 3)
        throw PaperAreaNotFound(Message("no leaf was found in the photograph"));
    LeafOutline leaf;
    const auto &outline = layers->outline;
    for (std::size_t k = 0; k < outline.size(); ++k) {
        const cv::Point2d from = outline[k], to = outline[(k + 1) % outline.size()];
        const int steps = std::max(1, static_cast<int>(std::ceil(cv::norm(to - from) / 2.)));
        for (int step = 0; step < steps; ++step)
            leaf.outline.push_back(from + (to - from) * (double(step) / steps));
    }
    leaf.edges = layers->leaf_edges;
    return leaf;
}

cv::Mat filled(const std::vector<cv::Point2d> &outline, cv::Size size) {
    constexpr int kShift = 4;
    std::vector<cv::Point> fixed;
    fixed.reserve(outline.size());
    for (const auto &point : outline)
        fixed.emplace_back(cvRound(point.x * (1 << kShift)), cvRound(point.y * (1 << kShift)));
    cv::Mat mask = cv::Mat::zeros(size, CV_8U);
    cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{fixed}, cv::Scalar(255), cv::LINE_8,
                 kShift);
    return mask;
}

std::vector<cv::Point2d> onCanvas(const detail::PageProjection &projection, const Canvas &canvas,
                                  const std::vector<cv::Point2d> &analysis) {
    const auto unrotated = canvas.unrotated_size.empty() ? canvas.size : canvas.unrotated_size;
    std::vector<cv::Point2d> output;
    output.reserve(analysis.size());
    for (const auto &flat : projection.inverse(analysis))
        if (detail::finite(flat))
            output.push_back(detail::rotatedPixel((flat.x - canvas.origin.x) * canvas.ppu,
                                                  (flat.y - canvas.origin.y) * canvas.yppu,
                                                  canvas.quarter_turns, unrotated));
    return output;
}
} // namespace

LeafOutline leafOutline(const Document &document, std::size_t page,
                        const PipelineCallbacks &callbacks) {
    auto leaf = analysisLeaf(document, page, callbacks);
    for (auto &point : leaf.outline)
        point /= document.analysis_scale;
    leaf.mask = filled(leaf.outline, sourceSize(document));
    return leaf;
}

LeafOutline leafOutline(const Document &document, std::size_t page, const Canvas &canvas,
                        const PipelineCallbacks &callbacks) {
    auto leaf = analysisLeaf(document, page, callbacks);
    const auto projection = detail::preparedProjection(document, page);
    leaf.outline = onCanvas(*projection, canvas, leaf.outline);
    if (leaf.outline.size() < 3)
        throw PaperAreaNotFound(Message("the leaf lies outside the corrected page"));
    leaf.mask = filled(leaf.outline, canvas.size);
    const cv::Size analysis = analysisSize(document);
    const auto frame =
        detail::perimeter({-.5, -.5, analysis.width - .5, analysis.height - .5}, 400);
    leaf.fill = 255 - filled(onCanvas(*projection, canvas, frame), canvas.size);
    return leaf;
}

LeafOutline leafOutline(const cv::Mat &image, const PipelineCallbacks &callbacks) {
    InputImage input;
    if (image.channels() == 1)
        cv::cvtColor(image, input.bgr, cv::COLOR_GRAY2BGR);
    else if (image.channels() == 4)
        cv::cvtColor(image, input.bgr, cv::COLOR_BGRA2BGR);
    else
        input.bgr = image;
    if (input.bgr.depth() != CV_8U)
        throw std::invalid_argument("a leaf outline needs 8-bit pixels");
    AnalysisOptions options;
    options.page_count = 1;
    const auto document = openDocument(std::move(input), {}, options, callbacks);
    return leafOutline(document, 0, callbacks);
}
} // namespace dewarper
