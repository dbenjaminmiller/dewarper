#include "model_runtime.hpp"
#include <opencv2/imgproc.hpp>

namespace dewarper::detail::models {
cv::Mat imageTensor(const cv::Mat &bgr, cv::Size size, const cv::Scalar &mean,
                    const cv::Scalar &scale, bool swap_rb) {
    cv::Mat resized = bgr;
    if (bgr.size() != size)
        cv::resize(bgr, resized, size, 0, 0, cv::INTER_LINEAR);
    if (swap_rb)
        cv::cvtColor(resized, resized, cv::COLOR_BGR2RGB);
    std::vector<cv::Mat> channels;
    cv::split(resized, channels);
    const int shape[] = {1, 3, size.height, size.width};
    cv::Mat tensor(4, shape, CV_32F);
    for (int c = 0; c < 3; ++c) {
        cv::Mat plane = tensorPlane(tensor, c);
        channels[static_cast<std::size_t>(c)].convertTo(plane, CV_32F);
        plane -= mean[c];
        plane *= scale[c];
    }
    return tensor;
}

cv::Mat tensorPlane(const cv::Mat &tensor, int plane) {
    return cv::Mat(tensor.size[2], tensor.size[3], CV_32F,
                   const_cast<float *>(tensor.ptr<float>(0, plane)));
}
} // namespace dewarper::detail::models
