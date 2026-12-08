#pragma once
#include "dewarper/page_geometry.hpp"

namespace dewarper {
PageModel refineDocumentAlignment(const PageModel &base,
                                  const std::vector<std::vector<cv::Point2d>> &lines,
                                  const std::vector<int> &axes, cv::Size image_size,
                                  const FitCheckpoint &checkpoint = {});
}
