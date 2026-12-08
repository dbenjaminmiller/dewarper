#pragma once

#include <algorithm>
#include <cstddef>

namespace dewarper::detail {
inline constexpr std::size_t tiff_queue_budget = std::size_t(128) << 20;

struct TiffWorkPlan {
    int block_rows;
    std::size_t in_flight;
    std::size_t block_bytes;
};

inline TiffWorkPlan tiffWorkPlan(int width, int height, int channels, int strip_rows,
                                 std::size_t workers) {
    const auto row_bytes = static_cast<std::size_t>(width) * channels;
    const auto target_rows = std::max<std::size_t>(1, (std::size_t(4) << 20) / row_bytes);
    const auto desired = std::min<std::size_t>(128, target_rows);
    const auto strips = std::max<std::size_t>(1, desired / strip_rows);
    const int rows = static_cast<int>(strips * strip_rows);
    const auto bytes = row_bytes * std::min(rows, height);
    const auto capacity = std::max<std::size_t>(1, tiff_queue_budget / (6 * bytes));
    return {rows, std::min(2 * workers + 2, capacity), bytes};
}
} // namespace dewarper::detail
