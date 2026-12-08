#pragma once

#include "dewarper/page_folds.hpp"
#include <array>
#include <limits>

namespace dewarper::detail {
struct FoldPrintRelation {
    bool valid_geometry = false;
    double least = std::numeric_limits<double>::infinity();
    double most = -std::numeric_limits<double>::infinity();
    std::array<double, 2> shares{0., 0.};
    int page_side = 0;
};

FoldPrintRelation measureFoldPrint(const PageFold &fold, const std::vector<cv::Point> &print,
                                   double clearance);
nlohmann::json foldPrintDiagnostics(const PageFold &fold, const FoldPrintRelation &relation);
} // namespace dewarper::detail
