#pragma once
#include <opencv2/core.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace dewarper::detail {
class DetectionSpatialIndex {
  public:
    explicit DetectionSpatialIndex(double cell_size) : cell_size_(cell_size) {}

    void add(std::size_t id, const cv::Rect2d &bounds) {
        const auto first = cell(bounds.tl()), last = cell(bounds.br());
        for (int y = first.y; y <= last.y; ++y)
            for (int x = first.x; x <= last.x; ++x)
                cells_[key(x, y)].push_back(id);
    }
    void add(std::size_t id, cv::Point2d point) {
        const auto at = cell(point);
        cells_[key(at.x, at.y)].push_back(id);
    }
    std::vector<std::size_t> candidates(const cv::Rect2d &bounds) const {
        std::vector<std::size_t> result;
        const auto first = cell(bounds.tl()), last = cell(bounds.br());
        for (int y = first.y; y <= last.y; ++y)
            for (int x = first.x; x <= last.x; ++x) {
                const auto found = cells_.find(key(x, y));
                if (found != cells_.end())
                    result.insert(result.end(), found->second.begin(), found->second.end());
            }
        std::sort(result.begin(), result.end());
        result.erase(std::unique(result.begin(), result.end()), result.end());
        return result;
    }
    const std::vector<std::size_t> &candidates(cv::Point2d point) const {
        const auto at = cell(point);
        const auto found = cells_.find(key(at.x, at.y));
        return found == cells_.end() ? empty_ : found->second;
    }

  private:
    cv::Point cell(cv::Point2d point) const {
        return {static_cast<int>(std::floor(point.x / cell_size_)),
                static_cast<int>(std::floor(point.y / cell_size_))};
    }
    static std::uint64_t key(int x, int y) {
        return (std::uint64_t(static_cast<std::uint32_t>(x)) << 32) | static_cast<std::uint32_t>(y);
    }
    double cell_size_;
    std::unordered_map<std::uint64_t, std::vector<std::size_t>> cells_;
    const std::vector<std::size_t> empty_;
};
} // namespace dewarper::detail
