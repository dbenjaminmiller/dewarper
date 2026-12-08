#pragma once
#include <wx/image.h>
#include <opencv2/core.hpp>
#include <algorithm>
namespace dewarper::gui {
inline wxImage imageFromRgb(const cv::Mat &rgb) {
    if (rgb.empty())
        return {};
    wxImage image(rgb.cols, rgb.rows);
    std::copy(rgb.data, rgb.data + rgb.total() * rgb.elemSize(), image.GetData());
    return image;
}
} // namespace dewarper::gui
