#pragma once

#include "dewarper/pipeline.hpp"

namespace dewarper::detail {
PageFold boundaryLine(const Document &document, const PageBoundary &boundary);
PageBoundary boundaryAt(const Document &document, const PageFold &line);
std::optional<BoundingFold> userBoundary(const Document &document, std::size_t page);
bool pagesStacked(const Document &document);
inline int facingSide(std::size_t page) { return page == 0 ? -1 : 1; }

PageFold likelyBoundary(const Document &document);
PageFold spreadDivision(const Document &document);
std::optional<std::size_t> dividingFold(const Document &document, std::size_t page,
                                        const std::vector<BoundingFold> &folds);
PageFold meetingLine(const Document &document, std::size_t page);

cv::Rect regionBeside(const BoundingFold &boundary, cv::Size size);
cv::Mat withoutFacingPage(const cv::Mat &gray, const BoundingFold &boundary);
PageFold uprightLine(double column, cv::Size size);
PageFold transposed(PageFold fold);

nlohmann::json boundaryJson(const PageBoundary &boundary);
PageBoundary boundaryFromJson(const nlohmann::json &saved);
} // namespace dewarper::detail
