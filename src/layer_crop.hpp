#pragma once
#include "render_cache.hpp"

namespace dewarper::detail {
bool includeFrameText(const DocumentEvidence &evidence, const cv::Mat &gray, cv::Mat &mask,
                      const cv::Mat &blocked = {});
int recoverFrameText(const DocumentEvidence &evidence, const cv::Mat &gray, const cv::Mat &page,
                     cv::Mat &marks);
cv::Mat layerPageMask(const LayerMeasurements &layers);
cv::Mat layerContentMask(const LayerMeasurements &layers, bool include_handwriting,
                         bool assessed_blank, const PipelineCallbacks &callbacks = {});
cv::Mat refineLayerContent(const cv::Mat &image, const cv::Mat &content, const cv::Mat &paper,
                           const cv::Mat &classic_support, bool frame_filled, json &diagnostics,
                           const PipelineCallbacks &callbacks = {});
cv::Mat corroboratedAmbiguousPrint(const cv::Mat &ambiguous, const cv::Mat &layer_page,
                                   const cv::Mat &physical_page, const cv::Mat &classic_support,
                                   json &diagnostics, const PipelineCallbacks &callbacks = {});
cv::Mat corroborateNewStandalonePrint(const cv::Mat &content, const cv::Mat &printed,
                                      const cv::Mat &unresolved, const cv::Mat &layer_page,
                                      const cv::Mat &physical_page, const cv::Mat &classic_support,
                                      const std::vector<cv::Point> &reference_outline,
                                      bool light_ink, json &diagnostics,
                                      const PipelineCallbacks &callbacks = {});
cv::Mat layerContentCropMask(const Document &document, const PageResult &fit,
                             const LayerMeasurements &layers, bool include_handwriting,
                             const PaperOutline *paper, const PipelineCallbacks &callbacks = {},
                             json *diagnostics = nullptr, PreparedRenderPage *prepared = nullptr);
PreparedContentCrop measureLayerContent(const Document &document, const PageResult &fit,
                                        const LayerMeasurements &layers,
                                        const PageProjection &projection, bool include_handwriting,
                                        const PaperOutline *paper, bool within_paper,
                                        const PipelineCallbacks &callbacks,
                                        PreparedRenderPage *prepared = nullptr);
} // namespace dewarper::detail
